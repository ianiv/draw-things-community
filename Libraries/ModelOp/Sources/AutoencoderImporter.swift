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
    case architectureMismatch(detected: Architecture)
    /// The weights fit this architecture, but in a naming the engine has no mapper for (Wan's
    /// diffusers layout, or a 2D-only copy of a 3D VAE).
    case layoutNotSupported(Layout)
    case destinationExists
    case referenceNotReadable
    case shapeMismatch(name: String, expected: [Int], actual: [Int])
    case unexpectedTensor(String)
    case missingDecoderWeights([String])
    case incompleteEncoder([String])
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

    public init?(version: ModelVersion) {
      switch version {
      case .v1, .v2, .sdxlBase, .sdxlRefiner, .ssd1b, .svdI2v, .pixart, .auraflow:
        self = .klF8(latentChannels: 4)
      case .sd3, .sd3Large, .flux1, .hiDreamI1, .zImage:
        self = .klF8(latentChannels: 16)
      case .ernieImage, .flux2, .flux2_9b, .flux2_4b, .flux3_5b, .fibo2, .mossImage, .ideogram4:
        self = .klF8(latentChannels: 32)
      case .wan21_1_3b, .wan21_14b, .qwenImage, .krea2, .cosmos2_5_2b, .cosmos2_5_2_9b,
        .longcatVideoAvatar1_5:
        self = .wan2_1
      case .wan22_5b:
        self = .wan2_2
      case .hunyuanVideo:
        self = .hunyuanVideo
      case .ltx2:
        self = .ltx2
      case .ltx2_3:
        self = .ltx2_3
      case .wurstchenStageB, .wurstchenStageC:
        self = .wurstchenStageA
      case .kandinsky21, .hiDreamO1, .qwenImage2_1, .seedvr2_3b, .seedvr2_7b, .minimaxH3,
        .minimaxH3Image:
        return nil
      }
    }

    public var versions: [ModelVersion] {
      switch self {
      case .klF8(let latentChannels):
        switch latentChannels {
        case 4:
          return [.v1, .v2, .sdxlBase, .sdxlRefiner, .ssd1b, .svdI2v, .pixart, .auraflow]
        case 16:
          return [.sd3, .sd3Large, .flux1, .hiDreamI1, .zImage]
        case 32:
          return [
            .ernieImage, .flux2, .flux2_9b, .flux2_4b, .flux3_5b, .fibo2, .mossImage, .ideogram4,
          ]
        default:
          return []
        }
      case .wan2_1:
        return [
          .wan21_1_3b, .wan21_14b, .qwenImage, .krea2, .cosmos2_5_2b, .cosmos2_5_2_9b,
          .longcatVideoAvatar1_5,
        ]
      case .wan2_2:
        return [.wan22_5b]
      case .hunyuanVideo:
        return [.hunyuanVideo]
      case .ltx2:
        return [.ltx2]
      case .ltx2_3:
        return [.ltx2_3]
      case .wurstchenStageA:
        return [.wurstchenStageB, .wurstchenStageC]
      }
    }
  }

  public struct Detection {
    public var architecture: Architecture
    public var layout: Layout
    public var hasEncoder: Bool
    public var isConvertible: Bool
    public var versions: [ModelVersion] { architecture.versions }
  }

  public struct Result {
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
    /// Tensors in the source file no mapper asked for.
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
    let hasEncoder = stateDict.keys.contains { $0.hasPrefix("encoder.") }
    if let convIn = stateDict["decoder.conv1.weight"], stateDict["decoder.head.2.weight"] != nil {
      let architecture: Architecture = convIn.shape[1] == 48 ? .wan2_2 : .wan2_1
      let layout: Layout = convIn.shape.count == 5 ? .original : .twoDimensional
      return Detection(
        architecture: architecture, layout: layout, hasEncoder: hasEncoder,
        isConvertible: layout == .original)
    }
    if let convIn = stateDict["decoder.conv_in.conv.weight"], convIn.shape.count == 5 {
      switch convIn.shape[1] {
      case 16:
        return Detection(
          architecture: .hunyuanVideo, layout: .original, hasEncoder: hasEncoder,
          isConvertible: true)
      case 128:
        // LTX-2 and LTX-2.3 differ only in their block layout, so ask the mappers.
        for architecture in [Architecture.ltx2_3, .ltx2] {
          let decoderKeys = Set(
            mapping(for: architecture, modifier: .none, part: .decoder).map.keys)
          if decoderKeys.isSubset(of: stateDict.keys) {
            return Detection(
              architecture: architecture, layout: .original, hasEncoder: hasEncoder,
              isConvertible: true)
          }
        }
        return nil
      default:
        return nil
      }
    }
    if let convIn = stateDict["decoder.conv_in.weight"] {
      if convIn.shape.count == 5 || stateDict["decoder.mid_block.attentions.0.to_qkv.weight"] != nil
      {
        let architecture: Architecture = convIn.shape[1] == 48 ? .wan2_2 : .wan2_1
        let layout: Layout = convIn.shape.count == 5 ? .diffusers : .twoDimensional
        return Detection(
          architecture: architecture, layout: layout, hasEncoder: hasEncoder,
          isConvertible: false)
      }
      guard convIn.shape.count == 4, [4, 16, 32].contains(convIn.shape[1]) else { return nil }
      let layout: Layout =
        stateDict.keys.contains { $0.contains(".mid_block.") } ? .diffusers : .original
      return Detection(
        architecture: .klF8(latentChannels: convIn.shape[1]), layout: layout,
        hasEncoder: hasEncoder, isConvertible: true)
    }
    if stateDict["up_blocks.0.0.weight"] != nil, stateDict["out_block.0.weight"] != nil {
      return Detection(
        architecture: .wurstchenStageA, layout: .original,
        hasEncoder: stateDict["in_block.1.weight"] != nil, isConvertible: true)
    }
    return nil
  }

  /// Writes the converted VAE to `destination`, which must not exist. With `reference` (the
  /// model's own VAE in engine format) every tensor is checked against the reference's names and
  /// reshaped to its shape, and the reference's other parts are carried over, because the engine
  /// reads every part of a VAE from the one file. On any failure nothing is left at
  /// `destination`.
  public func `import`(
    to destination: String, reference: String? = nil, progress: (Float) -> Void = { _ in }
  ) throws -> Result {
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
    guard detection.architecture == architecture else {
      throw Error.architectureMismatch(detected: detection.architecture)
    }
    let referenceShapes = try reference.map { try Self.shapes(ofStoreAt: $0) }
    let decoder = Self.mapping(
      for: architecture, modifier: modifier, part: .decoder, layout: detection.layout)
    let encoder = Self.mapping(
      for: architecture, modifier: modifier, part: .encoder, layout: detection.layout)
    let total = Float(max(decoder.map.count + encoder.map.count, 1))
    var consumed = Set<String>()
    var written = [Part: Set<String>]()
    var reshapedTensors = 0
    var carriedTensors = 0
    let graph = DynamicGraph()
    do {
      let result = try graph.openStore(destination, flags: .truncateWhenClose) { store in
        try store.withTransaction {
          var done = 0
          for (part, mapping) in [(Part.decoder, decoder), (Part.encoder, encoder)] {
            for (key, element) in mapping.map.sorted(by: { $0.key < $1.key }) {
              done += 1
              progress(Float(done) / total)
              guard let descriptor = stateDict[key] else { continue }
              consumed.insert(key)
              try archive.with(descriptor) {
                let tensor = Tensor<FloatType>(from: $0)
                for (name, value) in Self.split(tensor, by: element) {
                  let storeKey = "__\(part.rawValue)__[\(name)]"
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
                  written[part, default: []].insert(storeKey)
                }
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
      var expectedEncoder = encoder.storeKeys
      if let referenceShapes {
        expectedDecoder.formUnion(referenceShapes.keys.filter { $0.hasPrefix("__decoder__[") })
        expectedEncoder.formUnion(referenceShapes.keys.filter { $0.hasPrefix("__encoder__[") })
      }
      let missingDecoder = expectedDecoder.subtracting(written[.decoder] ?? [])
      guard missingDecoder.isEmpty else {
        throw Error.missingDecoderWeights(missingDecoder.sorted())
      }
      if let writtenEncoder = written[.encoder], !writtenEncoder.isEmpty {
        let missingEncoder = expectedEncoder.subtracting(writtenEncoder)
        guard missingEncoder.isEmpty else {
          throw Error.incompleteEncoder(missingEncoder.sorted())
        }
      }
    } catch {
      try? FileManager.default.removeItem(atPath: destination)
      throw error
    }
    var batchNormStatistics: (mean: [Float], variance: [Float])? = nil
    if case .klF8(32) = architecture, let meanDescriptor = stateDict["bn.running_mean"],
      let varianceDescriptor = stateDict["bn.running_var"]
    {
      consumed.formUnion(["bn.running_mean", "bn.running_var", "bn.num_batches_tracked"])
      let mean = try archive.with(meanDescriptor) { Tensor<Float>(from: $0) }
      let variance = try archive.with(varianceDescriptor) { Tensor<Float>(from: $0) }
      batchNormStatistics = (
        (0..<mean.shape[0]).map { mean[$0] }, (0..<variance.shape[0]).map { variance[$0] }
      )
    }
    return Result(
      filePath: destination, architecture: architecture, layout: detection.layout,
      decoderTensors: written[.decoder]?.count ?? 0, encoderTensors: written[.encoder]?.count ?? 0,
      carriedTensors: carriedTensors, reshapedTensors: reshapedTensors,
      unusedTensors: stateDict.keys.filter { !consumed.contains($0) }.sorted(),
      batchNormStatistics: batchNormStatistics)
  }
}

extension AutoencoderImporter {
  private enum Part: String {
    case decoder
    case encoder
  }

  private struct Mapping {
    /// Source tensor name (as `normalized` leaves it) to engine parameter names.
    var map: ModelWeightMapping
    var part: Part
    var storeKeys: Set<String> {
      Set(map.values.flatMap { $0 }.filter { !$0.isEmpty }.map { "__\(part.rawValue)__[\($0)]" })
    }
  }

  /// Builds the decoder or encoder the way FirstStage does for `architecture`, at a small size,
  /// and returns its weight mapping keyed by the source file's names. Wan and Hunyuan are built
  /// with more than one latent frame so their convolutions are 3D, as their VAE files store them.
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
      var map: ModelWeightMapping
      var sourcePrefix = ""
      switch (architecture, part) {
      case (.klF8(let latentChannels), .decoder):
        let (decoder, _, mapper) = Decoder(
          channels: [128, 256, 512, 512], numRepeat: 2, batchSize: 1, startWidth: width,
          startHeight: height, inputChannels: latentChannels, highPrecisionKeysAndValues: false,
          usesFlashAttention: false, paddingFinalConvLayer: true, format: .NHWC,
          quantLayer: latentChannels != 16)
        decoder.compile(
          inputs: graph.variable(.CPU, .NHWC(1, height, width, latentChannels), of: FloatType.self))
        map = mapper(format)
      case (.klF8(let latentChannels), .encoder):
        let (encoder, _, mapper) = Encoder(
          channels: [128, 256, 512, 512], numRepeat: 2, batchSize: 1, startWidth: width,
          startHeight: height, usesFlashAttention: false, format: .NHWC,
          quantLayer: latentChannels != 16, outputChannels: latentChannels)
        encoder.compile(
          inputs: graph.variable(.CPU, .NHWC(1, height * 8, width * 8, 3), of: FloatType.self))
        map = mapper(format)
      case (.wan2_1, .decoder), (.wan2_2, .decoder):
        let wan22 = architecture == .wan2_2
        let (mapper, decoder) = WanDecoderCausal3D(
          channels: wan22 ? [256, 512, 1024, 1024] : [96, 192, 384, 384], numRepeat: 2,
          startWidth: width, startHeight: height, startDepth: depth, paddingFinalConvLayer: true,
          wan22: wan22, outputChannels: isTransparent ? 4 : 3,
          highPrecisionFinalNorm: isTransparent, usesFlashAttention: false, format: .NHWC)
        decoder.compile(
          inputs: graph.variable(
            .CPU, .NHWC(depth, height, width, wan22 ? 48 : 16), of: FloatType.self))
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
        map = mapper(format)
      case (.hunyuanVideo, .decoder):
        let (mapper, decoder) = DecoderCausal3D(
          channels: [128, 256, 512, 512], numRepeat: 2, startWidth: width, startHeight: height,
          startDepth: depth, paddingFinalConvLayer: true, format: .NHWC)
        decoder.compile(
          inputs: graph.variable(.CPU, .NHWC(depth, height, width, 16), of: FloatType.self),
          causalAttentionMask(graph: graph, depth: depth))
        map = mapper(format)
      case (.hunyuanVideo, .encoder):
        let (mapper, encoder) = EncoderCausal3D(
          channels: [128, 256, 512, 512], numRepeat: 2, startWidth: width, startHeight: height,
          startDepth: depth, format: .NHWC)
        encoder.compile(
          inputs: graph.variable(
            .CPU, .NHWC((depth - 1) * 4 + 1, height * 8, width * 8, 3), of: FloatType.self),
          causalAttentionMask(graph: graph, depth: depth))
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
          paddingFinalConvLayer: true, format: .NHWC)
        decoder.compile(inputs: graph.variable(.CPU, .NHWC(2, 4, 4, 128), of: FloatType.self))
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
        map = mapper(format)
        sourcePrefix = "encoder."
      case (.wurstchenStageA, .decoder):
        let (decoder, mapper) = WurstchenStageADecoder(
          batchSize: 1, height: height * 2, width: width * 2)
        decoder.compile(
          inputs: graph.variable(.CPU, .NHWC(1, height, width, 4), of: FloatType.self))
        map = mapper(format)
      case (.wurstchenStageA, .encoder):
        let (encoder, mapper) = WurstchenStageAEncoder(batchSize: 1)
        encoder.compile(
          inputs: graph.variable(.CPU, .NHWC(1, height * 4, width * 4, 3), of: FloatType.self))
        map = mapper(format)
      }
      var normalized = ModelWeightMapping()
      for (key, value) in map {
        normalized[sourcePrefix + normalizedName(key)] = value
      }
      return Mapping(map: normalized, part: part)
    }
  }

  private static func causalAttentionMask(graph: DynamicGraph, depth: Int)
    -> DynamicGraph.Tensor<
      FloatType
    >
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
    var stateDict = [String: TensorDescriptor]()
    for (key, value) in original {
      stateDict[normalizedName(key)] = value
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
  )
    throws -> Int
  {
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
