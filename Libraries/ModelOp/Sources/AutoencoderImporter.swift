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
    /// The same tensor appears both with and without a checkpoint prefix, or in two namings.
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
    /// The names of the reference implementation (LDM, BFL, Wan, Hunyuan, LTX, Würstchen); for
    /// Qwen Image 2.1, Wan's names, as ComfyUI saves it.
    case original
    case diffusers
    /// A Wan VAE whose 3D convolutions were cut down to 2D.
    case twoDimensional
    /// Stable Diffusion's LDM names (`mid.block_1`, `up.N.block.M`), as ComfyUI saves
    /// Hunyuan's VAE. Hunyuan only.
    case ldm
  }

  /// The VAE families FirstStage builds, each shared by the versions in `versions`.
  public enum Architecture: Equatable {
    case klF8(latentChannels: Int)
    case wan2_1
    case wan2_2
    case qwenImage2_1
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
        [
          .ernieImage, .flux2, .flux2_9b, .flux2_4b, .flux3_5b, .fibo2, .mossImage, .ideogram4,
          .ideogram4_6,
        ]
      ),
      (
        .wan2_1,
        [
          .wan21_1_3b, .wan21_14b, .qwenImage, .krea2, .cosmos2_5_2b, .cosmos2_5_2_9b,
          .longcatVideoAvatar1_5,
        ]
      ),
      (.wan2_2, [.wan22_5b]),
      (.qwenImage2_1, [.qwenImage2_1]),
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
      case .klF8, .qwenImage2_1, .hunyuanVideo, .ltx2, .ltx2_3:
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
      case .klF8, .qwenImage2_1, .hunyuanVideo:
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
  /// reading weights. Nil when the file isn't a VAE of a family the engine builds; throws when it
  /// can't be read or names a tensor twice (`Error.duplicateTensor`).
  public static func detect(filePath: String) throws -> Detection? {
    let (_, stateDict, _) = try load(filePath: filePath)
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
    // Wan 2.1 (and Qwen Image Layered's transparent decoder), Wan 2.2 and Qwen Image 2.1 share
    // Wan's names and differ in their latent channels (`FirstStage.decode`'s builders).
    if let convIn = stateDict["decoder.conv1.weight"], let head = stateDict["decoder.head.2.weight"]
    {
      guard convIn.shape.count >= 4, let outputChannels = head.shape.first else { return nil }
      let layout: Layout = convIn.shape.count == 5 ? .original : .twoDimensional
      switch convIn.shape[1] {
      case 16, 48:
        return detection(
          convIn.shape[1] == 48 ? .wan2_2 : .wan2_1, layout, isTransparent: outputChannels == 4,
          isConvertible: layout == .original)
      case 64:
        // Its 3D kernels have a temporal size of 1, so a 2D copy holds the same weights.
        return detection(.qwenImage2_1, .original)
      default:
        return nil
      }
    }
    if let convIn = stateDict["decoder.conv_in.conv.weight"], convIn.shape.count == 5 {
      switch convIn.shape[1] {
      case 16:
        let isLDM = stateDict["decoder.mid.block_1.conv1.conv.weight"] != nil
        return detection(.hunyuanVideo, isLDM ? .ldm : .original)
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
        guard convIn.shape.count >= 4 else { return nil }
        switch convIn.shape[1] {
        case 16, 48:
          let isTransparent = stateDict["decoder.conv_out.weight"]?.shape.first == 4
          return detection(
            convIn.shape[1] == 48 ? .wan2_2 : .wan2_1,
            convIn.shape.count == 5 ? .diffusers : .twoDimensional, isTransparent: isTransparent,
            isConvertible: false)
        case 64:
          return detection(.qwenImage2_1, .diffusers)
        default:
          return nil
        }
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
    let (archive, loaded, loadedNames) = try Self.load(filePath: filePath)
    guard let detection = Self.detect(stateDict: loaded) else {
      throw Error.notAnAutoencoder
    }
    let (stateDict, fileNames) = try Self.canonicalized(
      loaded, fileNames: loadedNames, for: detection)
    let fileName = { (name: String) in fileNames[name] ?? name }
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
    if architecture == .qwenImage2_1 {
      consumed.formUnion(Self.qwenImage2_1TemporalTensors)
    }
    for mapping in mappings {
      consumed.formUnion(mapping.map.keys.filter { stateDict[$0] != nil })
    }
    // A source encoder the conversion drops is left out on purpose, not unused.
    let isDropped = { (name: String) in !convertsEncoder && architecture.isEncoderTensor(name) }
    let unused = stateDict.keys.filter { !consumed.contains($0) && !isDropped($0) }
    let unmapped = unused.filter { name in architecture.prefixes.contains { name.hasPrefix($0) } }
    guard unmapped.isEmpty else {
      throw Error.unmappedTensors(unmapped.map(fileName).sorted())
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
                if architecture == .qwenImage2_1 {
                  value = value.reshaped(
                    format: value.format,
                    shape: TensorShape(Self.qwenImage2_1Shape(Array(value.shape), of: key)))
                }
                if let referenceShapes {
                  guard let expected = referenceShapes[storeKey] else {
                    throw Error.unexpectedTensor(storeKey)
                  }
                  let actual = Array(value.shape)
                  if actual != expected {
                    guard actual.reduce(1, *) == expected.reduce(1, *) else {
                      throw Error.shapeMismatch(
                        name: fileName(key), expected: expected, actual: actual)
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
        try Self.verify(
          temporary, architecture: architecture, modifier: modifier, part: mapping.part,
          layout: detection.layout, shapes: written[mapping.part] ?? [:])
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
      unusedTensors: unused.map(fileName).sorted(), batchNormStatistics: batchNormStatistics)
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
    return build(architecture, modifier: modifier, part: part, layout: layout).mapping
  }

  /// `mapping(for:modifier:part:layout:)` with the compiled model it comes from, to read weights
  /// into.
  private static func build(
    _ architecture: Architecture, modifier: SamplerModifier, part: Part, layout: Layout
  ) -> (mapping: Mapping, model: Model, graph: DynamicGraph) {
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
      case (.qwenImage2_1, .decoder):
        // Channels as FirstStage builds it; the source's names are canonicalized to diffusers'.
        let decoder = QwenImage2_1Decoder(
          channels: [1152, 1152, 576, 288, 144], height: height, width: width,
          highPrecisionKeysAndValues: false, usesFlashAttention: false, format: .NHWC)
        decoder.compile(
          inputs: graph.variable(.CPU, .NHWC(1, height, width, 64), of: FloatType.self))
        model = decoder
        map = QwenImage2_1VAEMapping(channels: [1152, 1152, 576, 288, 144], part: .decoder)
      case (.qwenImage2_1, .encoder):
        let encoder = QwenImage2_1Encoder(
          channels: [96, 192, 384, 768, 768], height: height * 16, width: width * 16,
          usesFlashAttention: false, format: .NHWC)
        encoder.compile(
          inputs: graph.variable(.CPU, .NHWC(1, height * 16, width * 16, 4), of: FloatType.self))
        model = encoder
        map = QwenImage2_1VAEMapping(channels: [96, 192, 384, 768, 768], part: .encoder)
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
      return (Mapping(map: normalized, part: part), model, graph)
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

  /// Reads the written file into a freshly built decoder or encoder, the way FirstStage reads it,
  /// and fails unless every parameter is filled from a tensor of the same element count. The
  /// model and its weights go away on return, so decoder and encoder are never loaded together.
  /// LTX-2's encoder `conv_out` is the one exception: the file holds the checkpoint's 129 output
  /// channels, as the engine's own LTX-2 VAE files do, and the engine's encoder has 128 (the last
  /// one only matters in training) and reads the leading rows.
  private static func verify(
    _ filePath: String, architecture: Architecture, modifier: SamplerModifier, part: Part,
    layout: Layout, shapes: [String: [Int]]
  ) throws {
    let (_, model, graph) = build(architecture, modifier: modifier, part: part, layout: layout)
    var mismatched = [String]()
    let result = try graph.openStore(filePath, flags: .readOnly) { store in
      do {
        try store.read(part.rawValue, model: model, strict: true) {
          name, _, _, shape in
          let parameter = Array(shape)
          guard let stored = shapes[name],
            stored.reduce(1, *) == parameter.reduce(1, *)
              || (isLTX2EncoderOutput(name, architecture: architecture, part: part)
                && stored.count == parameter.count && stored[0] == parameter[0] + 1
                && stored.dropFirst().elementsEqual(parameter.dropFirst()))
          else {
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

  private static func isLTX2EncoderOutput(
    _ name: String, architecture: Architecture, part: Part
  ) -> Bool {
    guard architecture == .ltx2 || architecture == .ltx2_3, part == .encoder else { return false }
    return name == "__encoder__[t-conv_out-0-0]" || name == "__encoder__[t-conv_out-0-1]"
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

  /// Renames a detected layout's tensors to the names the family's mapper reads: ComfyUI's LDM
  /// names for Hunyuan become the diffusers names of Hunyuan's own release, ComfyUI's Wan names
  /// for Qwen Image 2.1 become diffusers' (`QwenImage2_1VAEMapping`), and Wan 2.2's nested
  /// `upsamples.N.upsamples.M` (`downsamples`) blocks are numbered straight through, as the Wan
  /// mapper counts them. `fileNames` (each name's name in the file) is carried along.
  private static func canonicalized(
    _ stateDict: [String: TensorDescriptor], fileNames: [String: String], for detection: Detection
  ) throws -> (stateDict: [String: TensorDescriptor], fileNames: [String: String]) {
    let rename: (String) -> String?
    switch (detection.architecture, detection.layout) {
    case (.hunyuanVideo, .ldm):
      let upBlocks =
        (stateDict.keys.compactMap { name -> Int? in
          let parts = name.split(separator: ".")
          guard parts.count > 2, parts[0] == "decoder", parts[1] == "up" else { return nil }
          return Int(parts[2])
        }.max() ?? -1) + 1
      rename = { hunyuanDiffusersName($0, upBlocks: upBlocks) }
    case (.qwenImage2_1, .original):
      rename = qwenImage2_1DiffusersName
    case (.wan2_2, .original):
      // The members of each block in WanDecoderCausal3D / WanEncoderCausal3D for Wan 2.2: three
      // residual blocks and an upsample (two and a downsample), none after the last block.
      let groupSizes = ["decoder.upsamples": [4, 4, 4, 3], "encoder.downsamples": [3, 3, 3, 2]]
      rename = { name in
        guard let (group, block, member) = wanNestedBlock(name) else { return name }
        guard let sizes = groupSizes[group], block < sizes.count, member < sizes[block] else {
          return nil
        }
        let offset = sizes[..<block].reduce(0, +)
        let parts = name.split(separator: ".", omittingEmptySubsequences: false)
        return ([group, "\(offset + member)"] + parts[5...].map(String.init)).joined(separator: ".")
      }
    default:
      return (stateDict, fileNames)
    }
    var renamed = [String: TensorDescriptor]()
    var renamedFileNames = [String: String]()
    var outOfRange = [String]()
    for (key, value) in stateDict {
      let fileName = fileNames[key] ?? key
      guard let name = rename(key) else {
        outOfRange.append(fileName)
        continue
      }
      guard renamed[name] == nil else {
        throw Error.duplicateTensor(fileName)
      }
      renamed[name] = value
      renamedFileNames[name] = fileName
    }
    guard outOfRange.isEmpty else {
      throw Error.unmappedTensors(outOfRange.sorted())
    }
    return (renamed, renamedFileNames)
  }

  /// One of ComfyUI's Wan names for Qwen Image 2.1's VAE in diffusers' form, nil for a block
  /// member the VAE doesn't have. Wan's `upsamples.N.upsamples.M` holds diffusers' three resnets
  /// of up block N and then its upsampler (`downsamples`: two resnets and a downsampler), and a
  /// residual block's `residual` sequence holds norm1, conv1, norm2 and conv2 at 0, 2, 3 and 6.
  private static func qwenImage2_1DiffusersName(_ name: String) -> String? {
    var parts = name.split(separator: ".", omittingEmptySubsequences: false).map(String.init)
    guard parts.count > 1 else { return name }
    switch parts[0] {
    case "conv1":
      parts[0] = "quant_conv"
      return parts.joined(separator: ".")
    case "conv2":
      parts[0] = "post_quant_conv"
      return parts.joined(separator: ".")
    case "decoder", "encoder":
      break
    default:
      return name
    }
    let isDecoder = parts[0] == "decoder"
    let block: [String]
    var rest: ArraySlice<String>
    switch parts[1] {
    case "conv1":
      parts[1] = "conv_in"
      return parts.joined(separator: ".")
    case "head":
      guard parts.count > 2, let layer = ["0": "norm_out", "2": "conv_out"][parts[2]] else {
        return nil
      }
      return ([parts[0], layer] + parts[3...]).joined(separator: ".")
    case "middle":
      guard parts.count > 2, let index = Int(parts[2]), (0...2).contains(index) else { return nil }
      if index == 1 {
        return ([parts[0], "mid_block", "attentions", "0"] + parts[3...]).joined(separator: ".")
      }
      block = [parts[0], "mid_block", "resnets", "\(index / 2)"]
      rest = parts[3...]
    case isDecoder ? "upsamples" : "downsamples":
      guard parts.count > 5, parts[3] == parts[1], let index = Int(parts[2]),
        let member = Int(parts[4])
      else { return nil }
      let resnets = isDecoder ? 3 : 2
      let group = isDecoder ? "up_blocks" : "down_blocks"
      if member == resnets {
        let resampler = isDecoder ? "upsampler" : "downsampler"
        return ([parts[0], group, "\(index)", resampler] + parts[5...]).joined(separator: ".")
      }
      guard member < resnets else { return nil }
      block = [parts[0], group, "\(index)", "resnets", "\(member)"]
      rest = parts[5...]
    default:
      return name
    }
    let residualLayers = ["0": "norm1", "2": "conv1", "3": "norm2", "6": "conv2"]
    switch rest.first {
    case "residual":
      guard rest.count > 1, let layer = residualLayers[rest[rest.startIndex + 1]] else {
        return nil
      }
      rest = [layer] + rest.dropFirst(2)
    case "shortcut":
      rest = ["conv_shortcut"] + rest.dropFirst()
    default:
      return nil
    }
    return (block + rest).joined(separator: ".")
  }

  /// The temporal convolutions of Qwen Image 2.1's resamplers (diffusers names): the upsamplers of
  /// up blocks 0–2 and the downsamplers of down blocks 1–3. QwenImage2_1Decoder and
  /// QwenImage2_1Encoder decode and encode one frame, for which they never run.
  private static let qwenImage2_1TemporalTensors: Set<String> = Set(
    ((0..<3).map { "decoder.up_blocks.\($0).upsampler.time_conv" }
      + (1..<4).map { "encoder.down_blocks.\($0).downsampler.time_conv" }).flatMap {
        ["\($0).weight", "\($0).bias"]
      })

  /// A Qwen Image 2.1 tensor's shape as the engine keeps it: QwenImage2_1Decoder and
  /// QwenImage2_1Encoder are 2D, so a 3D kernel (temporal size 1) loses its temporal axis, and an
  /// RMSNorm scale (`[C, 1, 1(, 1)]` in the source) is `[1, C, 1, 1]`.
  private static func qwenImage2_1Shape(_ shape: [Int], of name: String) -> [Int] {
    if name.hasSuffix(".gamma") {
      return [1, shape.reduce(1, *), 1, 1]
    }
    if shape.count == 5, shape[2] == 1 {
      return [shape[0], shape[1], shape[3], shape[4]]
    }
    return shape
  }

  /// `decoder.upsamples.N.upsamples.M.…` (or the encoder's `downsamples`) as
  /// (`decoder.upsamples`, N, M).
  private static func wanNestedBlock(_ name: String) -> (String, Int, Int)? {
    let parts = name.split(separator: ".", omittingEmptySubsequences: false)
    guard parts.count > 5,
      (parts[0] == "decoder" && parts[1] == "upsamples")
        || (parts[0] == "encoder" && parts[1] == "downsamples"),
      parts[3] == parts[1], let block = Int(parts[2]), let member = Int(parts[4])
    else { return nil }
    return ("\(parts[0]).\(parts[1])", block, member)
  }

  /// One of ComfyUI's LDM names for Hunyuan's VAE in the diffusers form the Hunyuan mapper reads.
  /// LDM counts up blocks from the output end; diffusers from the input end.
  private static func hunyuanDiffusersName(_ name: String, upBlocks: Int) -> String {
    var parts = name.split(separator: ".", omittingEmptySubsequences: false).map(String.init)
    guard parts.count > 2, parts[0] == "encoder" || parts[0] == "decoder" else { return name }
    switch parts[1] {
    case "mid":
      if parts[2].hasPrefix("block_"), let n = Int(parts[2].dropFirst("block_".count)) {
        parts.replaceSubrange(1...2, with: ["mid_block", "resnets", "\(n - 1)"])
      } else if parts[2] == "attn_1" {
        parts.replaceSubrange(1...2, with: ["mid_block", "attentions", "0"])
        let layers = [
          "norm": "group_norm", "q": "to_q", "k": "to_k", "v": "to_v", "proj_out": "to_out.0",
        ]
        if parts.count > 4, let layer = layers[parts[4]] {
          parts[4] = layer
        }
      }
    case "down", "up":
      guard parts.count > 4, let index = Int(parts[2]) else { return name }
      let isUp = parts[1] == "up"
      let blocks = [isUp ? "up_blocks" : "down_blocks", "\(isUp ? upBlocks - 1 - index : index)"]
      switch parts[3] {
      case "block":
        parts.replaceSubrange(1...3, with: blocks + ["resnets"])
      case "upsample":
        parts.replaceSubrange(1...3, with: blocks + ["upsamplers", "0"])
      case "downsample":
        parts.replaceSubrange(1...3, with: blocks + ["downsamplers", "0"])
      default:
        return name
      }
    case "norm_out":
      parts[1] = "conv_norm_out"
    default:
      break
    }
    return parts.joined(separator: ".").replacingOccurrences(
      of: ".nin_shortcut.", with: ".conv_shortcut.")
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

  /// The file's tensors under `normalizedName`'s names, with each one's name in the file.
  private static func load(filePath: String) throws -> (
    archive: TensorArchive, stateDict: [String: TensorDescriptor], fileNames: [String: String]
  ) {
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
    var fileNames = [String: String]()
    for (key, value) in original {
      let name = normalizedName(stripsModel ? String(key.dropFirst("model.".count)) : key)
      guard stateDict[name] == nil else {
        throw Error.duplicateTensor(key)
      }
      stateDict[name] = value
      fileNames[name] = key
    }
    return (archive, stateDict, fileNames)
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
