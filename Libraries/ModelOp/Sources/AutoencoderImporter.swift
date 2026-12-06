import Diffusion
import Fickling
import Foundation
import NNC
import ZIPFoundation

/// Converts a third-party VAE (PyTorch names, safetensors or pickle) into the engine's own VAE
/// format: `__decoder__[name]` / `__encoder__[name]` tensors named by the same builders and
/// mappers FirstStage reads them with.
public final class AutoencoderImporter {
  public enum Error: Swift.Error {
    case unsupportedVersion(ModelVersion)
    case notAnAutoencoder
    /// The file is a VAE for another family, or for the other variant of this one (the
    /// transparent Wan decoder of Qwen Image Layered versus the normal one).
    case architectureMismatch(detected: Architecture)
    /// The weights fit this architecture, but in a naming the engine has no mapper for (Wan's or
    /// LTX-2's diffusers layout, or a 2D-only copy of a 3D VAE).
    case layoutNotSupported(Layout)
    /// The same tensor appears both with and without a checkpoint prefix.
    case duplicateTensor(String)
    /// Tensors that belong to the VAE (by their prefix) but that no mapper reads.
    case unmappedTensors([String])
    case destinationExists
    case referenceNotReadable
    case shapeMismatch(name: String, expected: [Int], actual: [Int])
    case unexpectedTensor(String)
    case missingDecoderWeights([String])
    case incompleteEncoder([String])
    /// Reading the written file back into the engine's decoder or encoder failed.
    case verificationFailed(String)
    case tensorWritesFailed
  }

  public enum Layout: String {
    /// The names of the reference implementation (LDM, BFL, Wan, Hunyuan, LTX, Würstchen).
    case original
    case diffusers
    /// A Wan VAE whose 3D convolutions were cut down to 2D.
    case twoDimensional
  }

  /// The VAE families FirstStage builds, each shared by the versions in `versions`.
  public enum Architecture: Equatable {
    case klF8(latentChannels: Int)
    case wan2_1
    case wan2_2
    case hunyuanVideo
    case ltx2
    case ltx2_3
    case wurstchenStageA

    /// The versions FirstStage decodes with each family's builder.
    private static let families: [(architecture: Architecture, versions: [ModelVersion])] = [
      (
        .klF8(latentChannels: 4),
        [.v1, .v2, .sdxlBase, .sdxlRefiner, .ssd1b, .svdI2v, .pixart, .auraflow]
      ),
      (.klF8(latentChannels: 16), [.sd3, .sd3Large, .flux1, .hiDreamI1, .zImage]),
      (
        .klF8(latentChannels: 32),
        [.ernieImage, .flux2, .flux2_9b, .flux2_4b, .flux3_5b, .fibo2, .mossImage, .ideogram4]
      ),
      (
        .wan2_1,
        [
          .wan21_1_3b, .wan21_14b, .qwenImage, .krea2, .cosmos2_5_2b, .cosmos2_5_2_9b,
          .longcatVideoAvatar1_5,
        ]
      ),
      (.wan2_2, [.wan22_5b]),
      (.hunyuanVideo, [.hunyuanVideo]),
      (.ltx2, [.ltx2]),
      (.ltx2_3, [.ltx2_3]),
      (.wurstchenStageA, [.wurstchenStageB, .wurstchenStageC]),
    ]

    public init?(version: ModelVersion) {
      guard let family = Self.families.first(where: { $0.versions.contains(version) }) else {
        return nil
      }
      self = family.architecture
    }

    public var versions: [ModelVersion] {
      Self.families.first { $0.architecture == self }?.versions ?? []
    }

    /// Prefixes of the tensors that make up this family's VAE in a source file.
    fileprivate var prefixes: [String] {
      switch self {
      case .klF8, .hunyuanVideo, .ltx2, .ltx2_3:
        return ["decoder.", "encoder.", "quant_conv.", "post_quant_conv."]
      case .wan2_1, .wan2_2:
        return ["decoder.", "encoder.", "conv1.", "conv2."]
      case .wurstchenStageA:
        return ["in_block.", "down_blocks.", "up_blocks.", "out_block."]
      }
    }

    /// Whether a source tensor belongs to the encoder side (encoder and quantization).
    fileprivate func isEncoderTensor(_ name: String) -> Bool {
      switch self {
      case .klF8, .hunyuanVideo:
        return name.hasPrefix("encoder.") || name.hasPrefix("quant_conv.")
      case .wan2_1, .wan2_2:
        return name.hasPrefix("encoder.") || name.hasPrefix("conv1.")
      case .ltx2, .ltx2_3:
        return name.hasPrefix("encoder.")
      case .wurstchenStageA:
        return name.hasPrefix("in_block.") || name.hasPrefix("down_blocks.")
      }
    }
  }

  public struct Detection {
    /// For LTX-2 in the diffusers layout this is `.ltx2` whichever LTX-2 version it is; that
    /// layout can't be converted.
    public var architecture: Architecture
    public var layout: Layout
    public var hasEncoder: Bool
    /// Qwen Image Layered's Wan decoder, which also decodes alpha.
    public var isTransparent: Bool
    public var isConvertible: Bool
    public var versions: [ModelVersion] { architecture.versions }
  }

  /// What `import` wrote. A decoder-only file (`isDecoderOnly`, no encoder written because the
  /// source has none or the reference has none) has no encoder of any kind: nothing is carried
  /// over from the reference, so encoding has to use the model's own VAE (LocalImageGenerator's
  /// `autoencoderForEncoding` left on the model's file).
  public struct Conversion {
    public var filePath: String
    public var architecture: Architecture
    public var layout: Layout
    public var decoderTensors: Int
    public var encoderTensors: Int
    /// Tensors copied from the reference that belong to neither the decoder nor the encoder
    /// (LTX-2's audio decoder and vocoder, for example).
    public var carriedTensors: Int
    /// Written tensors whose shape was changed to the reference's (same element count).
    public var reshapedTensors: Int
    /// Tensors in the source file outside the VAE's own prefixes, which no mapper reads.
    public var unusedTensors: [String]
    public var hasEncoder: Bool { encoderTensors > 0 }
    public var isDecoderOnly: Bool { encoderTensors == 0 }
    /// FLUX.2's latent batch norm (`bn.running_mean` / `bn.running_var`). The engine doesn't read
    /// these from the VAE file: it uses the statistics in ModelZoo.latentsScalingForModel.
    public var batchNormStatistics: (mean: [Float], variance: [Float])?
  }

  private let filePath: String
  private let version: ModelVersion
  private let modifier: SamplerModifier

  public init(filePath: String, version: ModelVersion, modifier: SamplerModifier = .none) {
    self.filePath = filePath
    self.version = version
    self.modifier = modifier
  }

  /// The tensor names an engine-format VAE for `version` holds, as the converter writes them.
  public static func storeKeys(for version: ModelVersion, modifier: SamplerModifier = .none) -> (
    decoder: Set<String>, encoder: Set<String>
  )? {
    guard let architecture = Architecture(version: version) else { return nil }
    return (
      mapping(for: architecture, modifier: modifier, part: .decoder).storeKeys,
      mapping(for: architecture, modifier: modifier, part: .encoder).storeKeys
    )
  }

  /// Names the architecture and naming of a VAE from its tensor names and shapes, without
  /// reading weights.
  public static func detect(filePath: String) -> Detection? {
    guard let (_, stateDict) = try? load(filePath: filePath) else { return nil }
    return detect(stateDict: stateDict)
  }

  private static func detect(stateDict: [String: TensorDescriptor]) -> Detection? {
    func detection(
      _ architecture: Architecture, _ layout: Layout, isTransparent: Bool = false,
      isConvertible: Bool = true
    ) -> Detection {
      return Detection(
        architecture: architecture, layout: layout,
        hasEncoder: stateDict.keys.contains { architecture.isEncoderTensor($0) },
        isTransparent: isTransparent, isConvertible: isConvertible)
    }
    if let convIn = stateDict["decoder.conv1.weight"], let head = stateDict["decoder.head.2.weight"]
    {
      let layout: Layout = convIn.shape.count == 5 ? .original : .twoDimensional
      return detection(
        convIn.shape[1] == 48 ? .wan2_2 : .wan2_1, layout, isTransparent: head.shape[0] == 4,
        isConvertible: layout == .original)
    }
    if let convIn = stateDict["decoder.conv_in.conv.weight"], convIn.shape.count == 5 {
      switch convIn.shape[1] {
      case 16:
        return detection(.hunyuanVideo, .original)
      case 128:
        // LTX-2 and LTX-2.3 differ only in their block layout, so ask the mappers.
        for architecture in [Architecture.ltx2_3, .ltx2] {
          let decoderKeys = Set(
            mapping(for: architecture, modifier: .none, part: .decoder).map.keys)
          if decoderKeys.isSubset(of: stateDict.keys) {
            return detection(architecture, .original)
          }
        }
        if stateDict.keys.contains(where: { $0.hasPrefix("decoder.") && $0.contains(".resnets.") })
        {
          return detection(.ltx2, .diffusers, isConvertible: false)
        }
        return nil
      default:
        return nil
      }
    }
    if let convIn = stateDict["decoder.conv_in.weight"] {
      if convIn.shape.count == 5 || stateDict["decoder.mid_block.attentions.0.to_qkv.weight"] != nil
      {
        let isTransparent = stateDict["decoder.conv_out.weight"]?.shape[0] == 4
        return detection(
          convIn.shape[1] == 48 ? .wan2_2 : .wan2_1,
          convIn.shape.count == 5 ? .diffusers : .twoDimensional, isTransparent: isTransparent,
          isConvertible: false)
      }
      guard convIn.shape.count == 4, [4, 16, 32].contains(convIn.shape[1]) else { return nil }
      let isDiffusers = stateDict.keys.contains {
        ($0.hasPrefix("decoder.") || $0.hasPrefix("encoder.")) && $0.contains(".mid_block.")
      }
      return detection(
        .klF8(latentChannels: convIn.shape[1]), isDiffusers ? .diffusers : .original)
    }
    if stateDict["up_blocks.0.0.weight"] != nil, stateDict["out_block.0.weight"] != nil {
      return detection(.wurstchenStageA, .original)
    }
    return nil
  }

  /// Writes the converted VAE to `destination`, which must not exist; it's written next to it as
  /// `<destination>.part` and moved there only once complete. With `reference` (the model's own
  /// VAE in engine format) every tensor is checked against the reference's names and reshaped to
  /// its shape, and the reference's parts other than decoder and encoder are carried over,
  /// because the engine reads every part of a VAE from the one file. Either way the result is
  /// read back into the engine's decoder and encoder before it's moved into place.
  public func `import`(
    to destination: String, reference: String? = nil, progress: (Float) -> Void = { _ in }
  ) throws -> Conversion {
    guard let architecture = Architecture(version: version) else {
      throw Error.unsupportedVersion(version)
    }
    guard !FileManager.default.fileExists(atPath: destination) else {
      throw Error.destinationExists
    }
    let (archive, stateDict) = try Self.load(filePath: filePath)
    guard let detection = Self.detect(stateDict: stateDict) else {
      throw Error.notAnAutoencoder
    }
    guard detection.isConvertible else {
      throw Error.layoutNotSupported(detection.layout)
    }
    guard detection.architecture == architecture,
      detection.isTransparent == (modifier == .qwenimageLayered)
    else {
      throw Error.architectureMismatch(detected: detection.architecture)
    }
    let referenceShapes = try reference.map { try Self.shapes(ofStoreAt: $0) }
    let referenceHasEncoder =
      referenceShapes?.keys.contains { $0.hasPrefix("__encoder__[") } ?? true
    let convertsEncoder = detection.hasEncoder && referenceHasEncoder
    let decoder = Self.mapping(
      for: architecture, modifier: modifier, part: .decoder, layout: detection.layout)
    let encoder =
      convertsEncoder
      ? Self.mapping(
        for: architecture, modifier: modifier, part: .encoder, layout: detection.layout) : nil
    let mappings = [decoder] + (encoder.map { [$0] } ?? [])

    var replacements = [String: Tensor<FloatType>]()
    var consumed = Set<String>()
    if architecture == .wurstchenStageA && convertsEncoder {
      (replacements, consumed) = try Self.foldedStageABatchNorm(
        stateDict: stateDict, archive: archive)
    }
    if case .klF8(32) = architecture {
      consumed.formUnion(["bn.running_mean", "bn.running_var", "bn.num_batches_tracked"])
    }
    for mapping in mappings {
      consumed.formUnion(mapping.map.keys.filter { stateDict[$0] != nil })
    }
    // A source encoder the conversion drops is left out on purpose, not unused.
    let isDropped = { (name: String) in !convertsEncoder && architecture.isEncoderTensor(name) }
    let unused = stateDict.keys.filter { !consumed.contains($0) && !isDropped($0) }
    let unmapped = unused.filter { name in architecture.prefixes.contains { name.hasPrefix($0) } }
    guard unmapped.isEmpty else {
      throw Error.unmappedTensors(unmapped.sorted())
    }

    let temporary = destination + ".part"
    try? FileManager.default.removeItem(atPath: temporary)
    let total = Float(max(mappings.reduce(0) { $0 + $1.map.count }, 1))
    var written = [Part: [String: [Int]]]()
    var reshapedTensors = 0
    var carriedTensors = 0
    var batchNormStatistics: (mean: [Float], variance: [Float])? = nil
    let graph = DynamicGraph()
    do {
      let result = try graph.openStore(temporary, flags: .truncateWhenClose) { store in
        try store.withTransaction {
          var done = 0
          for mapping in mappings {
            for (key, element) in mapping.map.sorted(by: { $0.key < $1.key }) {
              done += 1
              progress(Float(done) / total)
              let tensor: Tensor<FloatType>
              if let replacement = replacements[key] {
                tensor = replacement
              } else if let descriptor = stateDict[key] {
                tensor = try archive.with(descriptor) { Tensor<FloatType>(from: $0).copied() }
              } else {
                continue
              }
              for (name, value) in Self.split(tensor, by: element) {
                let storeKey = "__\(mapping.part.rawValue)__[\(name)]"
                var value = value
                if let referenceShapes {
                  guard let expected = referenceShapes[storeKey] else {
                    throw Error.unexpectedTensor(storeKey)
                  }
                  let actual = Array(value.shape)
                  if actual != expected {
                    guard actual.reduce(1, *) == expected.reduce(1, *) else {
                      throw Error.shapeMismatch(name: key, expected: expected, actual: actual)
                    }
                    value = value.reshaped(format: value.format, shape: TensorShape(expected))
                    reshapedTensors += 1
                  }
                }
                try store.write(storeKey, tensor: value, strict: true)
                written[mapping.part, default: [:]][storeKey] = Array(value.shape)
              }
            }
          }
          if let reference {
            carriedTensors = try Self.carryOver(from: reference, to: store, graph: graph)
          }
        }
      }
      if case .failure = result {
        throw Error.tensorWritesFailed
      }
      var expectedDecoder = decoder.storeKeys
      if let referenceShapes {
        expectedDecoder.formUnion(referenceShapes.keys.filter { $0.hasPrefix("__decoder__[") })
      }
      let missingDecoder = expectedDecoder.subtracting((written[.decoder] ?? [:]).keys)
      guard missingDecoder.isEmpty else {
        throw Error.missingDecoderWeights(missingDecoder.sorted())
      }
      if let encoder {
        var expectedEncoder = encoder.storeKeys
        if let referenceShapes {
          expectedEncoder.formUnion(referenceShapes.keys.filter { $0.hasPrefix("__encoder__[") })
        }
        let missingEncoder = expectedEncoder.subtracting((written[.encoder] ?? [:]).keys)
        guard missingEncoder.isEmpty else {
          throw Error.incompleteEncoder(missingEncoder.sorted())
        }
      }
      for mapping in mappings {
        try Self.verify(temporary, into: mapping, shapes: written[mapping.part] ?? [:])
      }
      if case .klF8(32) = architecture, let meanDescriptor = stateDict["bn.running_mean"],
        let varianceDescriptor = stateDict["bn.running_var"]
      {
        let mean = try archive.with(meanDescriptor) { Tensor<Float>(from: $0) }
        let variance = try archive.with(varianceDescriptor) { Tensor<Float>(from: $0) }
        batchNormStatistics = (
          (0..<mean.shape[0]).map { mean[$0] }, (0..<variance.shape[0]).map { variance[$0] }
        )
      }
      try FileManager.default.moveItem(atPath: temporary, toPath: destination)
    } catch {
      try? FileManager.default.removeItem(atPath: temporary)
      throw error
    }
    return Conversion(
      filePath: destination, architecture: architecture, layout: detection.layout,
      decoderTensors: written[.decoder]?.count ?? 0, encoderTensors: written[.encoder]?.count ?? 0,
      carriedTensors: carriedTensors, reshapedTensors: reshapedTensors,
      unusedTensors: unused.sorted(), batchNormStatistics: batchNormStatistics)
  }
}

extension AutoencoderImporter {
  private enum Part: String {
    case decoder
    case encoder
  }

  private struct Mapping {
    /// Source tensor name (as `normalizedName` leaves it) to engine parameter names.
    var map: ModelWeightMapping
    var part: Part
    /// The compiled decoder or encoder the names come from, for reading the result back.
    var model: Model
    var graph: DynamicGraph
    var storeKeys: Set<String> {
      Set(map.values.flatMap { $0 }.filter { !$0.isEmpty }.map { "__\(part.rawValue)__[\($0)]" })
    }
  }

  /// Builds the decoder or encoder the way FirstStage does for `architecture`, at a small size,
  /// and returns its weight mapping keyed by the source file's names. Wan, Hunyuan and LTX-2 are
  /// built with more than one latent frame so their convolutions are 3D, as their VAE files store
  /// them. The final convolutions aren't padded to 4 channels as FirstStage pads them, so every
  /// parameter has the source's element count.
  private static func mapping(
    for architecture: Architecture, modifier: SamplerModifier, part: Part,
    layout: Layout = .original
  ) -> Mapping {
    let graph = DynamicGraph()
    return graph.withNoGrad {
      let format: ModelWeightFormat = layout == .diffusers ? .diffusers : .generativeModels
      let isTransparent = modifier == .qwenimageLayered
      let width = 8
      let height = 8
      let depth = 3
      let model: Model
      let map: ModelWeightMapping
      var sourcePrefix = ""
      switch (architecture, part) {
      case (.klF8(let latentChannels), .decoder):
        let (decoder, _, mapper) = Decoder(
          channels: [128, 256, 512, 512], numRepeat: 2, batchSize: 1, startWidth: width,
          startHeight: height, inputChannels: latentChannels, highPrecisionKeysAndValues: false,
          usesFlashAttention: false, paddingFinalConvLayer: false, format: .NHWC,
          quantLayer: latentChannels != 16)
        decoder.compile(
          inputs: graph.variable(.CPU, .NHWC(1, height, width, latentChannels), of: FloatType.self))
        model = decoder
        map = mapper(format)
      case (.klF8(let latentChannels), .encoder):
        let (encoder, _, mapper) = Encoder(
          channels: [128, 256, 512, 512], numRepeat: 2, batchSize: 1, startWidth: width,
          startHeight: height, usesFlashAttention: false, format: .NHWC,
          quantLayer: latentChannels != 16, outputChannels: latentChannels)
        encoder.compile(
          inputs: graph.variable(.CPU, .NHWC(1, height * 8, width * 8, 3), of: FloatType.self))
        model = encoder
        map = mapper(format)
      case (.wan2_1, .decoder), (.wan2_2, .decoder):
        let wan22 = architecture == .wan2_2
        let (mapper, decoder) = WanDecoderCausal3D(
          channels: wan22 ? [256, 512, 1024, 1024] : [96, 192, 384, 384], numRepeat: 2,
          startWidth: width, startHeight: height, startDepth: depth, paddingFinalConvLayer: false,
          wan22: wan22, outputChannels: isTransparent ? 4 : 3,
          highPrecisionFinalNorm: isTransparent, usesFlashAttention: false, format: .NHWC)
        decoder.compile(
          inputs: graph.variable(
            .CPU, .NHWC(depth, height, width, wan22 ? 48 : 16), of: FloatType.self))
        model = decoder
        map = mapper(format)
      case (.wan2_1, .encoder), (.wan2_2, .encoder):
        let wan22 = architecture == .wan2_2
        let scale = wan22 ? 16 : 8
        let (mapper, encoder) = WanEncoderCausal3D(
          channels: wan22 ? [160, 320, 640, 640] : [96, 192, 384, 384], numRepeat: 2,
          startWidth: width, startHeight: height, startDepth: depth, wan22: wan22,
          inputChannels: wan22 ? 12 : (isTransparent ? 4 : 3), usesFlashAttention: false,
          format: .NHWC)
        encoder.compile(
          inputs: graph.variable(
            .CPU, .NHWC((depth - 1) * 4 + 1, height * scale, width * scale, isTransparent ? 4 : 3),
            of: FloatType.self))
        model = encoder
        map = mapper(format)
      case (.hunyuanVideo, .decoder):
        let (mapper, decoder) = DecoderCausal3D(
          channels: [128, 256, 512, 512], numRepeat: 2, startWidth: width, startHeight: height,
          startDepth: depth, paddingFinalConvLayer: false, format: .NHWC)
        decoder.compile(
          inputs: graph.variable(.CPU, .NHWC(depth, height, width, 16), of: FloatType.self),
          causalAttentionMask(graph: graph, depth: depth))
        model = decoder
        map = mapper(format)
      case (.hunyuanVideo, .encoder):
        let (mapper, encoder) = EncoderCausal3D(
          channels: [128, 256, 512, 512], numRepeat: 2, startWidth: width, startHeight: height,
          startDepth: depth, format: .NHWC)
        encoder.compile(
          inputs: graph.variable(
            .CPU, .NHWC((depth - 1) * 4 + 1, height * 8, width * 8, 3), of: FloatType.self),
          causalAttentionMask(graph: graph, depth: depth))
        model = encoder
        map = mapper(format)
      case (.ltx2, .decoder), (.ltx2_3, .decoder):
        // Layers as FirstStage builds them for decoding.
        let isLTX2_3 = architecture == .ltx2_3
        let layers: [(channels: Int, numRepeat: Int, stride: (Int, Int, Int))] =
          isLTX2_3
          ? [
            (channels: 1024, numRepeat: 2, stride: (1, 1, 1)),
            (channels: 512, numRepeat: 2, stride: (2, 2, 2)),
            (channels: 512, numRepeat: 4, stride: (2, 2, 2)),
            (channels: 256, numRepeat: 6, stride: (2, 1, 1)),
            (channels: 128, numRepeat: 4, stride: (1, 2, 2)),
          ]
          : [
            (channels: 1024, numRepeat: 5, stride: (1, 1, 1)),
            (channels: 512, numRepeat: 5, stride: (2, 2, 2)),
            (channels: 256, numRepeat: 5, stride: (2, 2, 2)),
            (channels: 128, numRepeat: 5, stride: (2, 2, 2)),
          ]
        let (mapper, decoder) = LTX2VideoDecoderCausal3D(
          layers: layers, startWidth: 4, startHeight: 4, startDepth: 2,
          paddingMode: isLTX2_3 ? .zero : .reflect, residual: !isLTX2_3,
          paddingFinalConvLayer: false, format: .NHWC)
        decoder.compile(inputs: graph.variable(.CPU, .NHWC(2, 4, 4, 128), of: FloatType.self))
        model = decoder
        map = mapper(format)
        sourcePrefix = "decoder."
      case (.ltx2, .encoder), (.ltx2_3, .encoder):
        // Layers as FirstStage builds them for encoding.
        let isLTX2_3 = architecture == .ltx2_3
        let layers: [(channels: Int, numRepeat: Int, stride: (Int, Int, Int))] = [
          (channels: 128, numRepeat: 4, stride: (1, 1, 1)),
          (channels: 256, numRepeat: 6, stride: (1, 2, 2)),
          (channels: 512, numRepeat: isLTX2_3 ? 4 : 6, stride: (2, 1, 1)),
          (channels: 1024, numRepeat: 2, stride: (2, 2, 2)),
          (channels: isLTX2_3 ? 1024 : 2048, numRepeat: 2, stride: (2, 2, 2)),
        ]
        let (mapper, encoder) = LTX2VideoEncoderCausal3D(
          layers: layers, startWidth: 4, startHeight: 4, startDepth: 2,
          paddingMode: isLTX2_3 ? .zero : .reflect, format: .NHWC)
        encoder.compile(
          inputs: graph.variable(.CPU, .NHWC(9, 4 * 32, 4 * 32, 3), of: FloatType.self))
        model = encoder
        map = mapper(format)
        sourcePrefix = "encoder."
      case (.wurstchenStageA, .decoder):
        let (decoder, mapper) = WurstchenStageADecoder(
          batchSize: 1, height: height * 2, width: width * 2)
        decoder.compile(
          inputs: graph.variable(.CPU, .NHWC(1, height, width, 4), of: FloatType.self))
        model = decoder
        map = mapper(format)
      case (.wurstchenStageA, .encoder):
        let (encoder, mapper) = WurstchenStageAEncoder(batchSize: 1)
        encoder.compile(
          inputs: graph.variable(.CPU, .NHWC(1, height * 4, width * 4, 3), of: FloatType.self))
        model = encoder
        map = mapper(format)
      }
      var normalized = ModelWeightMapping()
      for (key, value) in map {
        normalized[sourcePrefix + normalizedName(key)] = value
      }
      return Mapping(map: normalized, part: part, model: model, graph: graph)
    }
  }

  private static func causalAttentionMask(graph: DynamicGraph, depth: Int)
    -> DynamicGraph.Tensor<FloatType>
  {
    var mask = Tensor<FloatType>(
      Array(repeating: 0, count: depth * depth), .CPU, .NHWC(depth, 1, depth, 1))
    for i in 0..<(depth - 1) {
      for j in (i + 1)..<depth {
        mask[i, 0, j, 0] = -FloatType.greatestFiniteMagnitude
      }
    }
    return graph.variable(mask)
  }

  /// Reads the written file into the compiled decoder or encoder, the way FirstStage reads it,
  /// and fails unless every parameter is filled from a tensor of the same element count.
  private static func verify(_ filePath: String, into mapping: Mapping, shapes: [String: [Int]])
    throws
  {
    var mismatched = [String]()
    let result = try mapping.graph.openStore(filePath, flags: .readOnly) { store in
      do {
        try store.read(mapping.part.rawValue, model: mapping.model, strict: true) {
          name, _, _, shape in
          guard let stored = shapes[name], stored.reduce(1, *) == shape.reduce(1, *) else {
            mismatched.append(name)
            return .fail
          }
          return .continue(name)
        }
      } catch {
        throw Error.verificationFailed(mismatched.first ?? "\(error)")
      }
    }
    guard case .success = result, mismatched.isEmpty else {
      throw Error.verificationFailed(mismatched.first ?? filePath)
    }
  }

  /// Stage A's encoder ends in a 1×1 convolution without bias followed by a batch norm
  /// (`down_blocks.3.0` / `down_blocks.3.1`, epsilon 1e-5); the engine's single convolution takes
  /// both, folded into the weight and bias WurstchenStageAEncoder's mapper names.
  private static func foldedStageABatchNorm(
    stateDict: [String: TensorDescriptor], archive: TensorArchive
  ) throws -> (tensors: [String: Tensor<FloatType>], consumed: Set<String>) {
    let convolution = "down_blocks.3.0.weight"
    let norm = ["weight", "bias", "running_mean", "running_var"].map { "down_blocks.3.1.\($0)" }
    guard let convolutionDescriptor = stateDict[convolution] else { return ([:], []) }
    let normDescriptors = norm.compactMap { stateDict[$0] }
    guard normDescriptors.count == norm.count else {
      throw Error.incompleteEncoder(norm.filter { stateDict[$0] == nil })
    }
    let weight = try archive.with(convolutionDescriptor) { Tensor<Float>(from: $0).copied() }
    let (gamma, beta, mean, variance) = try archive.with(normDescriptors) {
      (
        Tensor<Float>(from: $0[0]).copied(), Tensor<Float>(from: $0[1]).copied(),
        Tensor<Float>(from: $0[2]).copied(), Tensor<Float>(from: $0[3]).copied()
      )
    }
    let shape = Array(weight.shape)
    let rows = shape[0]
    let columns = shape.dropFirst().reduce(1, *)
    var matrix = weight.reshaped(.NC(rows, columns)).copied()
    var bias = Tensor<Float>(.CPU, .C(rows))
    for i in 0..<rows {
      let scale = gamma[i] / (variance[i] + 1e-5).squareRoot()
      for j in 0..<columns {
        matrix[i, j] = matrix[i, j] * scale
      }
      bias[i] = beta[i] - mean[i] * scale
    }
    return (
      [
        convolution: Tensor<FloatType>(
          from: matrix.reshaped(format: weight.format, shape: TensorShape(shape))),
        "down_blocks.3.1.bias": Tensor<FloatType>(from: bias),
      ],
      Set(norm + [convolution, "down_blocks.3.1.num_batches_tracked"])
    )
  }

  /// Drops the wrappers a VAE's names come with when it's saved inside a whole checkpoint, and
  /// gives older diffusers attention names their current form.
  private static func normalizedName(_ name: String) -> String {
    var name = name
    for prefix in ["first_stage_model.", "vae."] where name.hasPrefix(prefix) {
      name.removeFirst(prefix.count)
    }
    if name.contains(".attentions.") {
      name = name.replacingOccurrences(of: ".query.", with: ".to_q.")
        .replacingOccurrences(of: ".key.", with: ".to_k.")
        .replacingOccurrences(of: ".value.", with: ".to_v.")
        .replacingOccurrences(of: ".proj_attn.", with: ".to_out.0.")
    }
    return name
  }

  private static func load(filePath: String) throws -> (TensorArchive, [String: TensorDescriptor]) {
    let archive: TensorArchive
    var original = [String: TensorDescriptor]()
    if let safeTensors = SafeTensors(url: URL(fileURLWithPath: filePath)) {
      archive = safeTensors
      original = safeTensors.states
    } else if let zipArchive = Archive(url: URL(fileURLWithPath: filePath), accessMode: .read) {
      archive = zipArchive
      let rootObject = try Interpreter.unpickle(zip: zipArchive)
      let dictionary =
        rootObject["state_dict"] as? Interpreter.Dictionary ?? rootObject["module"]
        as? Interpreter.Dictionary ?? rootObject
      dictionary.forEach { key, value in
        guard let value = value as? TensorDescriptor else { return }
        original[key] = value
      }
    } else {
      throw UnpickleError.dataNotFound
    }
    // A bare `model.` wraps the whole state dict of some trainers' saves; only then is it not
    // part of a tensor's name (a whole checkpoint also has `model.diffusion_model.`).
    let stripsModel = !original.isEmpty && original.keys.allSatisfy { $0.hasPrefix("model.") }
    var stateDict = [String: TensorDescriptor]()
    for (key, value) in original {
      let name = normalizedName(stripsModel ? String(key.dropFirst("model.".count)) : key)
      guard stateDict[name] == nil else {
        throw Error.duplicateTensor(name)
      }
      stateDict[name] = value
    }
    return (archive, stateDict)
  }

  /// Splits a fused source tensor (Wan's `to_qkv`) along its first axis into the parameters the
  /// mapping names; an empty name is a part the engine doesn't keep.
  private static func split(_ tensor: Tensor<FloatType>, by element: ModelWeightElement) -> [(
    String, Tensor<FloatType>
  )] {
    guard element.count > 1 else {
      return element.first.map { [($0, tensor)] } ?? []
    }
    let shape = Array(tensor.shape)
    let rows = shape[0]
    let columns = shape.dropFirst().reduce(1, *)
    let matrix = tensor.reshaped(.NC(rows, columns))
    let offsets = element.offsets ?? (0..<element.count).map { $0 * rows / element.count }
    var parts = [(String, Tensor<FloatType>)]()
    for (i, name) in element.enumerated() where !name.isEmpty {
      let start = offsets[i]
      let end = i + 1 < offsets.count ? offsets[i + 1] : rows
      let part = matrix[start..<end, 0..<columns].copied()
      parts.append(
        (
          name,
          part.reshaped(format: tensor.format, shape: TensorShape([end - start] + shape[1...]))
        ))
    }
    return parts
  }

  private static func shapes(ofStoreAt filePath: String) throws -> [String: [Int]] {
    let graph = DynamicGraph()
    var shapes = [String: [Int]]()
    let result = graph.openStore(filePath, flags: .readOnly) { store in
      for key in store.keys {
        guard let tensor = store.read(like: key) else { continue }
        shapes[key] = Array(tensor.shape)
      }
    }
    guard case .success = result, !shapes.isEmpty else {
      throw Error.referenceNotReadable
    }
    return shapes
  }

  private static func carryOver(
    from reference: String, to store: DynamicGraph.Store, graph: DynamicGraph
  ) throws -> Int {
    var count = 0
    let result = try graph.openStore(
      reference, flags: .readOnly, externalStore: TensorData.externalStore(filePath: reference)
    ) { referenceStore in
      for key in referenceStore.keys
      where !key.hasPrefix("__decoder__[") && !key.hasPrefix("__encoder__[") {
        guard
          let tensor = referenceStore.read(key, codec: [.jit, .q6p, .q8p, .ezm7, .externalData])
        else {
          throw Error.referenceNotReadable
        }
        try store.write(key, tensor: tensor, strict: true)
        count += 1
      }
    }
    guard case .success = result else {
      throw Error.referenceNotReadable
    }
    return count
  }
}
