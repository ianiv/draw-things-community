import Diffusion
import DiffusionMappings
import Foundation
import ModelOp
import ModelZoo
import NNC
import XCTest

final class Ideogram4LoRATests: XCTestCase {
  private func writeSafeTensors(to url: URL, _ tensors: [(String, [Int], [Float])]) throws {
    var header = [String: Any]()
    var data = Data()
    for (key, shape, values) in tensors {
      precondition(shape.reduce(1, *) == values.count)
      let start = data.count
      values.withUnsafeBytes { data.append(contentsOf: $0) }
      header[key] = ["dtype": "F32", "shape": shape, "data_offsets": [start, data.count]]
    }
    var json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
    while json.count % 8 != 0 { json.append(0x20) }
    var length = UInt64(json.count).littleEndian
    var file = withUnsafeBytes(of: &length) { Data($0) }
    file.append(json)
    file.append(data)
    try file.write(to: url)
  }

  /// Runs `body` with a temporary folder that is also LoRAZoo's only folder, so nothing an import
  /// writes can land in a real models folder.
  private func withImportDirectory(_ body: (URL) throws -> Void) throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let previousUrls = ModelZoo.externalUrls
    let previousPreference = ModelZoo.isExternalUrlsPreferred
    ModelZoo.isExternalUrlsPreferred = true
    ModelZoo.externalUrls = [directory]
    defer {
      ModelZoo.externalUrls = previousUrls
      ModelZoo.isExternalUrlsPreferred = previousPreference
      try? FileManager.default.removeItem(at: directory)
    }
    try body(directory)
  }

  private func importLoRA(_ source: URL, into directory: URL) throws -> ModelVersion {
    let (version, _, _, _) = try LoRAImporter.import(
      downloadedFile: source.path, name: source.lastPathComponent, filename: "lora.ckpt",
      scaleFactor: 1, forceVersion: nil, outputDirectory: directory.path, progress: { _ in })
    return version
  }

  private func storedTensors(_ path: String) -> [String: Tensor<Float>] {
    var tensors = [String: Tensor<Float>]()
    DynamicGraph().openStore(path, flags: .readOnly) { store in
      for key in store.keys {
        tensors[key] = store.read(key).map { Tensor<Float>(from: $0) }
      }
    }
    return tensors
  }

  /// A rank-2 LoRA layer whose down rows are constant and whose up row r holds (r % 256, r / 256):
  /// both exact in Float16 and BFloat16, so a stored up row names the source row it came from.
  private func layer(_ module: String, input: Int, output: Int) -> [(String, [Int], [Float])] {
    [
      ("\(module).lora_A.weight", [2, input], Array(repeating: 0.125, count: 2 * input)),
      (
        "\(module).lora_B.weight", [output, 2],
        (0..<(output * 2)).map { $0 % 2 == 0 ? Float(($0 / 2) % 256) : Float($0 / 2 / 256) }
      ),
    ]
  }

  private func aiToolkitLayers(_ blocks: [Int]) -> [(String, [Int], [Float])] {
    blocks.flatMap { block -> [(String, [Int], [Float])] in
      let prefix = "diffusion_model.layers.\(block)"
      return layer("\(prefix).attention.qkv", input: 4_608, output: 13_824)
        + layer("\(prefix).attention.o", input: 4_608, output: 4_608)
        + layer("\(prefix).feed_forward.w1", input: 4_608, output: 12_288)
        + layer("\(prefix).feed_forward.w2", input: 12_288, output: 4_608)
        + layer("\(prefix).feed_forward.w3", input: 4_608, output: 12_288)
        + layer("\(prefix).adaln_modulation", input: 512, output: 18_432)
    }
  }

  /// Source row of stored row `row` in a head-interleaved Q or K part, mirroring
  /// `ModelWeightElement.write`'s `interleavedOutput`: within each 256-wide head, the stored row
  /// 2 i + j comes from the source row j * 128 + i.
  private func interleavedSource(_ row: Int) -> Int {
    let head = row / 256
    let within = row % 256
    return head * 256 + (within % 2) * 128 + within / 2
  }

  private func assertUp(
    _ tensors: [String: Tensor<Float>], name: String, rows: Int, sourceOffset: Int,
    interleaved: Bool, _ message: String
  ) {
    guard let up = tensors["__dit__[\(name)]__up__"] else {
      XCTFail("No up for \(name) (\(message))")
      return
    }
    XCTAssertEqual(Array(up.shape), [rows, 2], message)
    for row in [0, 1, 2, 3, 127, 128, 129, 255, 256, 257, rows - 1] {
      let source = sourceOffset + (interleaved ? interleavedSource(row) : row)
      XCTAssertEqual(up[row, 0], Float(source % 256), "\(message) row \(row)")
      XCTAssertEqual(up[row, 1], Float(source / 256), "\(message) row \(row)")
    }
  }

  func testAIToolkitFileIsDetectedAndSplit() throws {
    try withImportDirectory { directory in
      let source = directory.appendingPathComponent("ideogram.safetensors")
      try writeSafeTensors(to: source, aiToolkitLayers([0, 33]))
      XCTAssertEqual(try importLoRA(source, into: directory), .ideogram4)
      let tensors = storedTensors(directory.appendingPathComponent("lora.ckpt").path)
      // Q, K, V, O, W1, W2, W3 and four modulations per block.
      XCTAssertEqual(tensors.keys.filter { $0.hasSuffix("__up__") }.count, 2 * 11)
      XCTAssertEqual(tensors.keys.filter { $0.hasSuffix("__down__") }.count, 2 * 11)
      let (fixed, main, _, _) = LoRAImporter.modelWeightsMapping(
        by: .ideogram4, qkNorm: true, dualAttentionLayers: [], format: [.generativeModels])
      for block in [0, 33] {
        let prefix = "diffusion_model.layers.\(block)"
        guard let qkv = main["\(prefix).attention.qkv.weight"], qkv.count == 3 else {
          XCTFail("No QKV mapping for \(prefix)")
          continue
        }
        for (part, name) in qkv.enumerated() {
          assertUp(
            tensors, name: name, rows: 4_608, sourceOffset: part * 4_608, interleaved: part < 2,
            "\(prefix) qkv \(part)")
          XCTAssertEqual(tensors["__dit__[\(name)]__down__"].map { Array($0.shape) }, [2, 4_608])
        }
        for (key, rows) in [
          ("attention.o", 4_608), ("feed_forward.w1", 12_288), ("feed_forward.w2", 4_608),
          ("feed_forward.w3", 12_288),
        ] {
          guard let name = main["\(prefix).\(key).weight"]?.first else {
            XCTFail("No mapping for \(prefix).\(key)")
            continue
          }
          assertUp(
            tensors, name: name, rows: rows, sourceOffset: 0, interleaved: false,
            "\(prefix) \(key)")
        }
        guard let adaln = fixed["\(prefix).adaln_modulation.weight"], adaln.count == 4 else {
          XCTFail("No modulation mapping for \(prefix)")
          continue
        }
        for (part, name) in adaln.enumerated() {
          assertUp(
            tensors, name: name, rows: 4_608, sourceOffset: part * 4_608, interleaved: false,
            "\(prefix) adaln \(part)")
          XCTAssertEqual(tensors["__dit__[\(name)]__down__"].map { Array($0.shape) }, [2, 512])
        }
      }
    }
  }

  func testReferenceProjectionIsImported() throws {
    try withImportDirectory { directory in
      let source = directory.appendingPathComponent("reference.safetensors")
      try writeSafeTensors(
        to: source,
        layer("diffusion_model.ref_latent_proj", input: 512, output: 4_608)
          + layer("diffusion_model.layers.5.attention.o", input: 4_608, output: 4_608))
      XCTAssertEqual(try importLoRA(source, into: directory), .ideogram4_6)
      let tensors = storedTensors(directory.appendingPathComponent("lora.ckpt").path)
      XCTAssertEqual(tensors.keys.filter { $0.hasSuffix("__up__") }.count, 2)
      assertUp(
        tensors, name: "t-ref_latent_proj-0-0", rows: 4_608, sourceOffset: 0, interleaved: false,
        "ref_latent_proj")
      XCTAssertEqual(
        tensors["__dit__[t-ref_latent_proj-0-0]__down__"].map { Array($0.shape) }, [2, 512])
    }
  }

  func testDiffusersSpellingIsDetected() throws {
    try withImportDirectory { directory in
      let source = directory.appendingPathComponent("diffusers.safetensors")
      let prefix = "transformer.layers.7.attention"
      try writeSafeTensors(
        to: source,
        layer("\(prefix).to_q", input: 4_608, output: 4_608)
          + layer("\(prefix).to_k", input: 4_608, output: 4_608)
          + layer("\(prefix).to_v", input: 4_608, output: 4_608)
          + layer("\(prefix).to_out.0", input: 4_608, output: 4_608))
      XCTAssertEqual(try importLoRA(source, into: directory), .ideogram4)
      let tensors = storedTensors(directory.appendingPathComponent("lora.ckpt").path)
      XCTAssertEqual(tensors.keys.filter { $0.hasSuffix("__up__") }.count, 4)
      let (_, main, _, _) = LoRAImporter.modelWeightsMapping(
        by: .ideogram4, qkNorm: true, dualAttentionLayers: [], format: [.diffusers])
      for (key, interleaved) in [("to_q", true), ("to_k", true), ("to_v", false)] {
        guard let name = main["layers.7.attention.\(key).weight"]?.first else {
          XCTFail("No mapping for \(key)")
          continue
        }
        assertUp(
          tensors, name: name, rows: 4_608, sourceOffset: 0, interleaved: interleaved, key)
      }
    }
  }

  func testZImageWidthStaysZImage() throws {
    try withImportDirectory { directory in
      let source = directory.appendingPathComponent("zimage.safetensors")
      try writeSafeTensors(
        to: source,
        layer("diffusion_model.layers.0.attention.qkv", input: 3_840, output: 11_520)
          + layer("diffusion_model.layers.29.feed_forward.w1", input: 3_840, output: 10_240)
          + layer("diffusion_model.layers.29.feed_forward.w3", input: 3_840, output: 10_240)
          + layer("diffusion_model.layers.29.adaLN_modulation.0", input: 256, output: 15_360))
      XCTAssertEqual(try importLoRA(source, into: directory), .zImage)
    }
  }

  /// LoKr factors whose columns multiply to `input`: W1 4 × 4 and W2 (output / 4) × (input / 4)
  /// as a rank-2 product.
  private func lokrLayer(_ module: String, input: Int, output: Int) -> [(String, [Int], [Float])] {
    [
      ("\(module).lokr_w1", [4, 4], Array(repeating: 1, count: 16)),
      ("\(module).lokr_w2_a", [output / 4, 2], Array(repeating: 0.125, count: output / 2)),
      ("\(module).lokr_w2_b", [2, input / 4], Array(repeating: 0.125, count: input / 2)),
    ]
  }

  private func lohaLayer(_ module: String, input: Int, output: Int) -> [(String, [Int], [Float])] {
    ["w1", "w2"].flatMap { factor -> [(String, [Int], [Float])] in
      [
        ("\(module).hada_\(factor)_a", [output, 2], Array(repeating: 0.125, count: output * 2)),
        ("\(module).hada_\(factor)_b", [2, input], Array(repeating: 0.125, count: input * 2)),
      ]
    }
  }

  private func detectedVersion(_ tensors: [(String, [Int], [Float])])
    throws -> ModelVersion
  {
    var version: ModelVersion? = nil
    try withImportDirectory { directory in
      let source = directory.appendingPathComponent("lora.safetensors")
      try writeSafeTensors(to: source, tensors)
      version = try importLoRA(source, into: directory)
    }
    return try XCTUnwrap(version)
  }

  func testKohyaNamesAreDetected() throws {
    try withImportDirectory { directory in
      let source = directory.appendingPathComponent("kohya.safetensors")
      try writeSafeTensors(
        to: source,
        [
          ("lora_unet_layers_3_attention_qkv.lora_down.weight", [2, 4_608]),
          ("lora_unet_layers_3_attention_qkv.lora_up.weight", [13_824, 2]),
          ("lora_unet_layers_3_feed_forward_w2.lora_down.weight", [2, 12_288]),
          ("lora_unet_layers_3_feed_forward_w2.lora_up.weight", [4_608, 2]),
        ].map { ($0.0, $0.1, Array(repeating: Float(0.125), count: $0.1.reduce(1, *))) })
      XCTAssertEqual(try importLoRA(source, into: directory), .ideogram4)
      let tensors = storedTensors(directory.appendingPathComponent("lora.ckpt").path)
      XCTAssertEqual(tensors.keys.filter { $0.hasSuffix("__up__") }.count, 4)
    }
  }

  func testPartialModulesAreDetected() throws {
    let prefix = "transformer.layers.2.attention"
    XCTAssertEqual(
      try detectedVersion(
        layer("\(prefix).to_k", input: 4_608, output: 4_608)
          + layer("\(prefix).to_v", input: 4_608, output: 4_608)
          + layer("\(prefix).to_out.0", input: 4_608, output: 4_608)), .ideogram4)
    XCTAssertEqual(
      try detectedVersion(
        layer("diffusion_model.layers.4.feed_forward.w2", input: 12_288, output: 4_608)),
      .ideogram4)
    XCTAssertEqual(
      try detectedVersion(
        layer("diffusion_model.layers.4.attention.o", input: 4_608, output: 4_608)),
      .ideogram4)
  }

  func testLoKrAndLoHaAreDetected() throws {
    XCTAssertEqual(
      try detectedVersion(
        lokrLayer("diffusion_model.layers.5.attention.o", input: 4_608, output: 4_608)
          + lokrLayer("diffusion_model.layers.5.feed_forward.w2", input: 12_288, output: 4_608)),
      .ideogram4)
    // Block 31 alone says Ideogram 4, whatever the widths.
    XCTAssertEqual(
      try detectedVersion(
        lokrLayer("lycoris_layers_31_attention_o", input: 4_608, output: 4_608)), .ideogram4)
    XCTAssertEqual(
      try detectedVersion(
        lohaLayer("diffusion_model.layers.6.feed_forward.w1", input: 4_608, output: 12_288)),
      .ideogram4)
  }

  func testZImageLoKrStaysZImage() throws {
    XCTAssertEqual(
      try detectedVersion(
        lokrLayer("diffusion_model.layers.29.feed_forward.w3", input: 3_840, output: 10_240)
          + lokrLayer("diffusion_model.layers.0.attention.to_out.0", input: 3_840, output: 3_840)),
      .zImage)
  }

  /// Ernie Image's blocks are `layers_N_self_attention_` and `layers_N_mlp_`, 4,096 wide, and it
  /// has 36 of them, so blocks 30 to 33 must not read as Ideogram 4's.
  func testErnieImageIsNotIdeogram() throws {
    XCTAssertEqual(
      try detectedVersion(
        [31, 33, 35].flatMap { block in
          layer(
            "diffusion_model.layers.\(block).self_attention.to_q", input: 4_096, output: 4_096)
            + layer("diffusion_model.layers.\(block).mlp.linear_fc2", input: 12_288, output: 4_096)
        }), .ernieImage)
  }

  /// Ideogram 4.0 runs `Ideogram4Fixed` without references and 4.6 with them; a LoRA imported
  /// against the 4.6 graph must name every shared layer as the 4.0 graph does.
  func testFixedNamesAgreeWithAndWithoutReferences() {
    let graph = DynamicGraph()
    let textLength = 4
    let imageLength = 16
    let referenceLength = 6
    func mapping(_ hasReferences: Bool) -> [String: [String]] {
      let (mapper, fixed) = Ideogram4Fixed(
        timesteps: 1, hasReferenceIndicator: hasReferences,
        referenceLength: hasReferences ? referenceLength : 0)
      var inputs: [DynamicGraph.AnyTensor] = [
        graph.variable(.CPU, .HWC(1, textLength, 64), of: FloatType.self),
        graph.variable(Ideogram4IndicatorIDs(textLength: textLength, imageLength: 0)),
        graph.variable(Ideogram4IndicatorIDs(textLength: 0, imageLength: imageLength)),
        graph.variable(Ideogram4TimeEmbedding(timestep: 1, of: FloatType.self)),
      ]
      if hasReferences {
        inputs += [
          graph.variable(.CPU, .HWC(1, referenceLength, 512), of: FloatType.self),
          graph.variable(Ideogram4IndicatorIDs(textLength: referenceLength, imageLength: 0)),
        ]
      }
      fixed.compile(inputs: inputs)
      return mapper(.generativeModels).mapValues { Array($0) }
    }
    let base = mapping(false)
    let withReferences = mapping(true)
    XCTAssertEqual(base.count, 34 * 2 + 12)
    for (key, value) in base {
      XCTAssertEqual(withReferences[key], value, key)
    }
    XCTAssertEqual(
      Set(withReferences.keys).subtracting(base.keys),
      ["ref_latent_proj.weight", "ref_latent_proj.bias", "reference_latent_indicator.weight"])
  }

  /// Both versions decode with FLUX.2's 32-channel KL-f8 VAE, so a VAE converts for either.
  func testBothVersionsShareTheFlux2VAEArchitecture() {
    XCTAssertEqual(
      AutoencoderImporter.Architecture(version: .ideogram4_6), .klF8(latentChannels: 32))
    XCTAssertEqual(
      AutoencoderImporter.Architecture(version: .ideogram4),
      AutoencoderImporter.Architecture(version: .flux2))
  }

  /// A LoRA without `ref_latent_proj` stays Ideogram 4.0 unless told otherwise; forcing 4.6 maps
  /// it against the 4.6 graph.
  func testForcedVersionWins() throws {
    try withImportDirectory { directory in
      let source = directory.appendingPathComponent("forced.safetensors")
      try writeSafeTensors(
        to: source, layer("diffusion_model.layers.5.attention.o", input: 4_608, output: 4_608))
      let (version, _, _, _) = try LoRAImporter.import(
        downloadedFile: source.path, name: source.lastPathComponent, filename: "lora.ckpt",
        scaleFactor: 1, forceVersion: .ideogram4_6, outputDirectory: directory.path,
        progress: { _ in })
      XCTAssertEqual(version, .ideogram4_6)
    }
  }

  /// The published Ideogram 4.6 dev LoRA given by `IDEOGRAM_4_6_LORA` (ai-toolkit, 34 blocks of
  /// six layers): detection and the number of layers it fills, nothing else.
  func testPublishedAdapterIsDetected() throws {
    guard let path = ProcessInfo.processInfo.environment["IDEOGRAM_4_6_LORA"] else {
      throw XCTSkip("Set IDEOGRAM_4_6_LORA")
    }
    try withImportDirectory { directory in
      XCTAssertEqual(
        try importLoRA(URL(fileURLWithPath: path), into: directory), .ideogram4_6)
      var upCount = 0
      var downCount = 0
      DynamicGraph().openStore(
        directory.appendingPathComponent("lora.ckpt").path, flags: .readOnly
      ) { store in
        upCount = store.keys.filter { $0.hasSuffix("__up__") }.count
        downCount = store.keys.filter { $0.hasSuffix("__down__") }.count
      }
      XCTAssertEqual(upCount, 34 * 11)
      XCTAssertEqual(downCount, 34 * 11)
    }
  }
}
