import Diffusion
import Foundation
import ModelOp
import ModelZoo
import NNC
import XCTest

final class QwenImage2_1LoRATests: XCTestCase {
  func testImportSharedProjectionsAndPackedModulation() throws {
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
    // Include shared input / timestep projections as well as the last block, whose fixed
    // graph deliberately contains only K/V. Alpha differs from rank to check scaling.
    let projections: [(String, Int, Int)] = [
      ("img_in", 64, 4096), ("txt_in.in_layer", 4096, 4096),
      ("txt_in.out_layer", 4096, 4096),
      ("time_text_embed.timestep_embedder.linear_1", 256, 4096),
      ("time_text_embed.timestep_embedder.linear_2", 4096, 4096),
      ("modulation.1", 4096, 16384), ("norm_out.linear", 4096, 4096),
      ("proj_out", 4096, 64),
      ("transformer_blocks.31.attn.to_q", 4096, 4096),
      ("transformer_blocks.31.attn.to_k", 4096, 4096),
      ("transformer_blocks.31.img_mlp.gate_layer", 4096, 12288),
    ]
    var header = [String: Any]()
    var data = Data()
    func append(_ key: String, shape: [Int], values: [Float]) {
      let start = data.count
      values.withUnsafeBytes { data.append(contentsOf: $0) }
      header[key] = ["dtype": "F32", "shape": shape, "data_offsets": [start, data.count]]
    }
    for (key, input, output) in projections {
      append(
        "\(key).lora_A.default.weight", shape: [2, input],
        values: (0..<(2 * input)).map { Float($0 / input + 1) / 8 })
      append(
        "\(key).lora_B.default.weight", shape: [output, 2],
        values: (0..<(output * 2)).map { Float($0 / (4096 * 2) + 1) / 16 })
      append("\(key).alpha", shape: [], values: [1])
    }
    var json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
    while json.count % 8 != 0 { json.append(0x20) }
    var length = UInt64(json.count).littleEndian
    var file = withUnsafeBytes(of: &length) { Data($0) }
    file.append(json)
    file.append(data)
    let source = directory.appendingPathComponent("adapter.safetensors")
    try file.write(to: source)
    let (version, _, _, _) = try LoRAImporter.import(
      downloadedFile: source.path, name: "Qwen 2.1 test", filename: "adapter.ckpt",
      scaleFactor: 1, forceVersion: nil, progress: { _ in })
    XCTAssertEqual(version, .qwenImage2_1)
    let (fixed, main, _, _) = LoRAImporter.modelWeightsMapping(
      by: version, qkNorm: false, dualAttentionLayers: [], format: [.diffusers])
    for (key, _, _) in projections {
      if let fixedNames = fixed[key + ".weight"], let mainNames = main[key + ".weight"] {
        XCTAssertEqual(Array(fixedNames), Array(mainNames), key)
      }
    }
    let graph = DynamicGraph()
    graph.openStore(directory.appendingPathComponent("adapter.ckpt").path, flags: .readOnly) {
      store in
      XCTAssertEqual(store.keys.filter { $0.hasSuffix("__up__") }.count, projections.count + 3)
      for (key, input, output) in projections {
        let names = (main[key + ".weight"] ?? fixed[key + ".weight"])!
        for (part, name) in names.enumerated() {
          let down = Tensor<Float>(from: store.read("__dit__[\(name)]__down__")!)
          let up = Tensor<Float>(from: store.read("__dit__[\(name)]__up__")!)
          XCTAssertEqual(Array(down.shape), [2, input])
          XCTAssertEqual(Array(up.shape), [output / names.count, 2])
          let expected = Float(part + 1) * 3 / 256
          XCTAssertEqual(
            up[0, 0] * down[0, 0] + up[0, 1] * down[1, 0], expected,
            accuracy: 1e-6, key)
        }
      }
    }
  }

  func testImportPackedGateUpProjection() throws {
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
    var header = [String: Any]()
    var data = Data()
    func append(_ key: String, shape: [Int], values: [Float]) {
      let start = data.count
      values.withUnsafeBytes { data.append(contentsOf: $0) }
      header[key] = ["dtype": "F32", "shape": shape, "data_offsets": [start, data.count]]
    }
    // Block 31's attention identifies the file as Qwen Image 2.1.
    append(
      "diffusion_model.transformer_blocks.31.attn.to_q.lora_A.weight", shape: [2, 4096],
      values: Array(repeating: 1.0 / 8, count: 2 * 4096))
    append(
      "diffusion_model.transformer_blocks.31.attn.to_q.lora_B.weight", shape: [4096, 2],
      values: Array(repeating: 1.0 / 16, count: 4096 * 2))
    // Gate rows hold 1/16 and up rows 3/16 (block 3) or 5/16 (block 4), so each half's
    // products tell which projection the rows landed in.
    let hidden = 12_288
    let fused: [(block: Int, down: String, up: String, alpha: String, upValue: Float)] = [
      (
        3, "diffusion_model.transformer_blocks.3.img_mlp.gate_up.lora_A.weight",
        "diffusion_model.transformer_blocks.3.img_mlp.gate_up.lora_B.weight",
        "diffusion_model.transformer_blocks.3.img_mlp.gate_up.alpha", 3.0 / 16
      ),
      (
        4, "lora_unet_transformer_blocks_4_img_mlp_gate_up.lora_down.weight",
        "lora_unet_transformer_blocks_4_img_mlp_gate_up.lora_up.weight",
        "lora_unet_transformer_blocks_4_img_mlp_gate_up.alpha", 5.0 / 16
      ),
    ]
    for entry in fused {
      append(entry.down, shape: [2, 4096], values: Array(repeating: 1.0 / 8, count: 2 * 4096))
      append(
        entry.up, shape: [hidden * 2, 2],
        values: (0..<(hidden * 2 * 2)).map { $0 / 2 < hidden ? 1.0 / 16 : entry.upValue })
      append(entry.alpha, shape: [], values: [1])
    }
    var json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
    while json.count % 8 != 0 { json.append(0x20) }
    var length = UInt64(json.count).littleEndian
    var file = withUnsafeBytes(of: &length) { Data($0) }
    file.append(json)
    file.append(data)
    let source = directory.appendingPathComponent("adapter.safetensors")
    try file.write(to: source)
    let (version, _, _, _) = try LoRAImporter.import(
      downloadedFile: source.path, name: "Qwen 2.1 gate_up test", filename: "adapter.ckpt",
      scaleFactor: 1, forceVersion: nil, progress: { _ in })
    XCTAssertEqual(version, .qwenImage2_1)
    let (_, main, reverse, _) = LoRAImporter.modelWeightsMapping(
      by: version, qkNorm: false, dualAttentionLayers: [], format: [.diffusers])
    let graph = DynamicGraph()
    graph.openStore(directory.appendingPathComponent("adapter.ckpt").path, flags: .readOnly) {
      store in
      XCTAssertEqual(store.keys.filter { $0.hasSuffix("__up__") }.count, 1 + 2 * fused.count)
      for entry in fused {
        let prefix = "transformer_blocks.\(entry.block).img_mlp"
        guard let gate = main["\(prefix).gate_layer.weight"]?.first,
          let up = main["\(prefix).proj.weight"]?.first
        else {
          XCTFail("No gate or up projection mapped for block \(entry.block)")
          continue
        }
        XCTAssertTrue(gate.contains("ffn_gate_proj"), gate)
        XCTAssertTrue(up.contains("ffn_up_proj"), up)
        XCTAssertEqual(main["\(prefix).gate_up.weight"].map { Array($0) }, [gate, up])
        XCTAssertEqual(reverse[gate], ["\(prefix).gate_layer.weight"])
        for (name, value) in [(gate, Float(1) / 16), (up, entry.upValue)] {
          guard let downTensor = store.read("__dit__[\(name)]__down__"),
            let upTensor = store.read("__dit__[\(name)]__up__")
          else {
            XCTFail("Missing \(name) for block \(entry.block)")
            continue
          }
          let down = Tensor<Float>(from: downTensor)
          let upWeight = Tensor<Float>(from: upTensor)
          XCTAssertEqual(Array(down.shape), [2, 4096])
          XCTAssertEqual(Array(upWeight.shape), [hidden, 2])
          // Alpha 1 over rank 2 halves the product.
          let expected = 2 * value / 8 / 2
          for row in [0, hidden / 2, hidden - 1] {
            XCTAssertEqual(
              upWeight[row, 0] * down[0, 0] + upWeight[row, 1] * down[1, 0], expected,
              accuracy: 1e-6, "\(name) row \(row)")
          }
        }
      }
    }
  }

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

  /// Runs `body` with LoRAs written to a temporary folder.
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

  /// One LoKr source layer's factors: `outer` is W1 (m × n) and `inner` W2 (p × q), each full or,
  /// with a rank, its A · B.
  private struct LoKrLayer {
    var module: String
    var group: String
    var outer: (Int, Int)
    var inner: (Int, Int)
    var outerRank: Int? = nil
    var innerRank: Int? = nil
    var alpha: Float? = nil
    /// The shape of a Tucker core (`lokr_t2`), which LyCORIS writes for convolution layers.
    var tucker: [Int]? = nil

    var factorNames: [String] {
      (outerRank == nil ? ["w1"] : ["w1_a", "w1_b"])
        + (innerRank == nil ? ["w2"] : ["w2_a", "w2_b"])
    }

    func shape(_ factor: String) -> [Int] {
      switch factor {
      case "w1": return [outer.0, outer.1]
      case "w1_a": return [outer.0, outerRank!]
      case "w1_b": return [outerRank!, outer.1]
      case "w2": return [inner.0, inner.1]
      case "w2_a": return [inner.0, innerRank!]
      default: return [innerRank!, inner.1]
      }
    }

    /// Element i of every factor is 1 + (i % 7) / 64.
    func tensors() -> [(String, [Int], [Float])] {
      var result = factorNames.map { factor -> (String, [Int], [Float]) in
        let shape = shape(factor)
        return (
          "\(module).lokr_\(factor)", shape,
          (0..<shape.reduce(1, *)).map { 1 + Float($0 % 7) / 64 }
        )
      }
      if let alpha { result.append(("\(module).alpha", [], [alpha])) }
      if let tucker {
        result.append(
          ("\(module).lokr_t2", tucker, Array(repeating: 1, count: tucker.reduce(1, *))))
      }
      return result
    }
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

  func testLoKrImportNamesEveryLayer() throws {
    // Every key format the importer reads (kohya, LyCORIS, PEFT, ComfyUI with and without
    // `model.`, diffusers' `transformer.` and plain), the fused gate_up, the top-level layers,
    // and layers it has no weight for (a norm, an unknown name, a convolution with a Tucker
    // core), which are skipped.
    let layers: [LoKrLayer] = [
      LoKrLayer(
        module: "lora_unet_transformer_blocks_0_attn_to_q", group: "x_q~0", outer: (4, 4),
        inner: (1_024, 1_024), outerRank: 1, innerRank: 2, alpha: 4),
      LoKrLayer(
        module: "lycoris_transformer_blocks_1_attn_to_k", group: "x_k~1", outer: (4, 4),
        inner: (1_024, 1_024), innerRank: 2),
      LoKrLayer(
        module: "diffusion_model.transformer_blocks.2.img_mlp.gate_up",
        group: "ffn_gate_proj+ffn_up_proj~2", outer: (8, 8), inner: (3_072, 512), innerRank: 2,
        alpha: 1),
      LoKrLayer(
        module: "model.diffusion_model.transformer_blocks.3.attn.to_out.0", group: "x_o~3",
        outer: (4, 4), inner: (1_024, 1_024), innerRank: 2),
      LoKrLayer(
        module: "transformer.transformer_blocks.4.img_mlp.gate_layer", group: "ffn_gate_proj~4",
        outer: (4, 4), inner: (3_072, 1_024), innerRank: 2),
      LoKrLayer(
        module: "transformer_blocks.4.img_mlp.proj", group: "ffn_up_proj~4", outer: (4, 4),
        inner: (3_072, 1_024), innerRank: 2),
      LoKrLayer(
        module: "diffusion_model.transformer_blocks.31.img_mlp.out", group: "ffn_down_proj~31",
        outer: (4, 4), inner: (1_024, 3_072), innerRank: 2),
      LoKrLayer(
        module: "diffusion_model.transformer_blocks.31.attn.to_v", group: "x_v~31",
        outer: (4, 4), inner: (1_024, 1_024), innerRank: 2),
      LoKrLayer(
        module: "diffusion_model.modulation.1",
        group: "x_ada_ln_0+x_ada_ln_1+x_ada_ln_2+x_ada_ln_3~0", outer: (4, 4),
        inner: (4_096, 1_024), innerRank: 2),
      LoKrLayer(
        module: "diffusion_model.img_in", group: "x_embedder~0", outer: (4, 4), inner: (1_024, 16),
        outerRank: 1, alpha: 3),
      LoKrLayer(
        module: "diffusion_model.proj_out", group: "linear~0", outer: (4, 4), inner: (16, 1_024)),
      LoKrLayer(
        module: "lora_unet_txt_in_in_layer", group: "context_embedder_0~0", outer: (4, 4),
        inner: (1_024, 1_024), innerRank: 2),
      LoKrLayer(
        module: "diffusion_model.txt_in.out_layer", group: "context_embedder_1~0", outer: (4, 4),
        inner: (1_024, 1_024), innerRank: 2),
      LoKrLayer(
        module: "diffusion_model.time_text_embed.timestep_embedder.linear_1",
        group: "t_embedder_0~0", outer: (4, 4), inner: (1_024, 64)),
      LoKrLayer(
        module: "diffusion_model.time_text_embed.timestep_embedder.linear_2",
        group: "t_embedder_1~0", outer: (4, 4), inner: (1_024, 1_024), innerRank: 2),
      LoKrLayer(
        module: "diffusion_model.norm_out.linear", group: "ada_ln_0~0", outer: (4, 4),
        inner: (1_024, 1_024), innerRank: 2),
      LoKrLayer(
        module: "diffusion_model.transformer_blocks.5.attn.norm_q", group: "", outer: (2, 2),
        inner: (64, 1)),
      LoKrLayer(
        module: "diffusion_model.unknown_layer", group: "", outer: (4, 4), inner: (1_024, 1_024),
        innerRank: 2),
      LoKrLayer(
        module: "diffusion_model.patch_conv", group: "", outer: (4, 4), inner: (16, 16),
        tucker: [16, 16, 3, 3]),
    ]
    try withImportDirectory { directory in
      let source = directory.appendingPathComponent("lokr.safetensors")
      try writeSafeTensors(to: source, layers.flatMap { $0.tensors() })
      let (version, embedding, _, loHa) = try LoRAImporter.import(
        downloadedFile: source.path, name: "Qwen 2.1 LoKr", filename: "lokr.ckpt",
        scaleFactor: 1, forceVersion: nil, progress: { _ in })
      XCTAssertEqual(version, .qwenImage2_1)
      XCTAssertFalse(embedding)
      XCTAssertFalse(loHa)
      let path = directory.appendingPathComponent("lokr.ckpt").path
      let tensors = storedTensors(path)
      let expected = Set(
        layers.filter { !$0.group.isEmpty }.flatMap { layer in
          layer.factorNames.map { "__dit__[lokr~\(layer.group)]__\($0)__" }
        })
      XCTAssertEqual(Set(tensors.keys), expected)
      // alpha / rank of the last low-rank factor goes on the outer factor; with both factors full
      // there is no rank, so no alpha either.
      for (group, factor, scale) in [
        ("x_q~0", "w1_a", Float(4) / 2), ("ffn_gate_proj+ffn_up_proj~2", "w1", Float(1) / 2),
        ("x_embedder~0", "w1_a", Float(3)), ("linear~0", "w1", Float(1)),
        ("x_k~1", "w1", Float(1)),
      ] {
        guard let tensor = tensors["__dit__[lokr~\(group)]__\(factor)__"] else {
          XCTFail("No \(factor) for \(group)")
          continue
        }
        for row in 1..<3 {
          XCTAssertEqual(
            tensor[row, 0], (1 + Float((row * tensor.shape[1]) % 7) / 64) * scale,
            accuracy: 1e-2, group)
        }
      }
      // The inner factors are copied as they are.
      if let inner = tensors["__dit__[lokr~linear~0]__w2__"] {
        XCTAssertEqual(Array(inner.shape), [16, 1_024])
        XCTAssertEqual(inner[0, 5], 1 + 5 / 64, accuracy: 1e-2)
      } else {
        XCTFail("No w2 for linear~0")
      }
      let factors = LoKr.factors(DynamicGraph(), of: [path])
      XCTAssertEqual(factors["ffn_gate_proj+ffn_up_proj~2"]?.first?.outputCount, 24_576)
      XCTAssertEqual(factors["ffn_gate_proj+ffn_up_proj~2"]?.first?.inputCount, 4_096)
      XCTAssertEqual(factors["ffn_down_proj~31"]?.first?.inputCount, 12_288)
      XCTAssertEqual(
        factors["x_ada_ln_0+x_ada_ln_1+x_ada_ln_2+x_ada_ln_3~0"]?.first?.outputCount, 16_384)
      XCTAssertEqual(factors["x_embedder~0"]?.first?.inputCount, 64)
      XCTAssertEqual(factors["x_q~0"]?.first?.outerRank, 1)
    }
  }

  func testLoKrWithOnlyAttentionIsDetected() throws {
    try withImportDirectory { directory in
      let source = directory.appendingPathComponent("attention.safetensors")
      let layers = ["q", "k", "v"].map {
        LoKrLayer(
          module: "lora_unet_transformer_blocks_31_attn_to_\($0)", group: "x_\($0)~31",
          outer: (4, 4), inner: (1_024, 1_024), innerRank: 2)
      }
      try writeSafeTensors(to: source, layers.flatMap { $0.tensors() })
      let (version, _, _, _) = try LoRAImporter.import(
        downloadedFile: source.path, name: "Qwen 2.1 attention LoKr", filename: "attention.ckpt",
        scaleFactor: 1, forceVersion: nil, progress: { _ in })
      XCTAssertEqual(version, .qwenImage2_1)
      XCTAssertEqual(
        Set(storedTensors(directory.appendingPathComponent("attention.ckpt").path).keys),
        Set(
          layers.flatMap { layer in
            layer.factorNames.map { "__dit__[lokr~\(layer.group)]__\($0)__" }
          }))
    }
  }

  func testLoKrImportRefusesWhatItCannotRun() throws {
    let mapped = LoKrLayer(
      module: "diffusion_model.transformer_blocks.2.img_mlp.gate_up", group: "", outer: (8, 8),
      inner: (3_072, 512), innerRank: 2)
    let cases: [(String, [(String, [Int], [Float])], String, LoRAImporter.UnsupportedLoKrReason)] =
      [
        (
          "dora",
          mapped.tensors() + [
            (
              "diffusion_model.transformer_blocks.2.img_mlp.gate_up.dora_scale", [24_576, 1],
              Array(repeating: 1, count: 24_576)
            )
          ],
          "diffusion_model.transformer_blocks.2.img_mlp.gate_up", .doRA
        ),
        (
          "tucker",
          mapped.tensors() + [
            (
              "diffusion_model.transformer_blocks.3.attn.to_q.lokr_w1", [4, 4],
              Array(repeating: 1, count: 16)
            ),
            (
              "diffusion_model.transformer_blocks.3.attn.to_q.lokr_w2", [64, 64],
              Array(repeating: 1, count: 4_096)
            ),
            (
              "diffusion_model.transformer_blocks.3.attn.to_q.lokr_t2", [16, 16, 1, 1],
              Array(repeating: 1, count: 256)
            ),
          ],
          "diffusion_model.transformer_blocks.3.attn.to_q", .tucker
        ),
        (
          "nothing",
          LoKrLayer(
            module: "diffusion_model.unknown_layer", group: "", outer: (4, 4),
            inner: (1_024, 1_024), innerRank: 2
          ).tensors(),
          "diffusion_model.unknown_layer", .noMatchingLayers
        ),
      ]
    try withImportDirectory { directory in
      for (name, tensors, module, reason) in cases {
        let source = directory.appendingPathComponent("\(name).safetensors")
        try writeSafeTensors(to: source, tensors)
        XCTAssertThrowsError(
          try LoRAImporter.import(
            downloadedFile: source.path, name: name, filename: "\(name).ckpt", scaleFactor: 1,
            forceVersion: .qwenImage2_1, progress: { _ in }), name
        ) { error in
          guard
            case .unsupportedLoKr(let actualModule, let actualReason)? =
              error as? LoRAImporter.Error
          else {
            XCTFail("\(name): \(error)")
            return
          }
          XCTAssertEqual(actualModule, module, name)
          XCTAssertEqual(actualReason, reason, name)
          XCTAssertTrue(error.localizedDescription.contains(module), name)
        }
      }
    }
  }

  func testPublishedAdapterMergedAndSeparateInference() throws {
    let environment = ProcessInfo.processInfo.environment
    guard let checkpoint = environment["QWEN_IMAGE_2_1_CHECKPOINT"],
      let source = environment["QWEN_IMAGE_2_1_LORA"]
    else {
      throw XCTSkip("Set QWEN_IMAGE_2_1_CHECKPOINT and QWEN_IMAGE_2_1_LORA")
    }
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
    let (version, _, _, _) = try LoRAImporter.import(
      downloadedFile: source, name: "Qwen 2.1 published adapter", filename: "adapter.ckpt",
      scaleFactor: 1, forceVersion: nil, progress: { _ in })
    XCTAssertEqual(version, .qwenImage2_1)
    let adapter = directory.appendingPathComponent("adapter.ckpt").path
    let graph = DynamicGraph()
    let (rank, filesRequireMerge) = LoRALoader.rank(graph, of: [adapter], modelFile: checkpoint)
    XCTAssertGreaterThan(rank, 0)
    let keys = LoRALoader.keys(graph, of: [adapter], modelFile: checkpoint)
    let sourceFile = try FileHandle(forReadingFrom: URL(fileURLWithPath: source))
    defer { try? sourceFile.close() }
    let headerLength = sourceFile.readData(ofLength: 8).withUnsafeBytes {
      Int(UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)))
    }
    let header = try XCTUnwrap(
      JSONSerialization.jsonObject(with: sourceFile.readData(ofLength: headerLength))
        as? [String: Any])
    XCTAssertEqual(keys.count, header.keys.filter { $0.hasSuffix(".lora_A.default.weight") }.count)
    let lora = [
      LoRAConfiguration(
        file: adapter, weight: 0.75, version: version,
        isLoHa: false, modifier: .none, mode: .all)
    ]
    let configuration = LoRANetworkConfiguration(
      rank: rank, scale: 1, highPrecision: false, keys: keys)
    let mapping = Dictionary(uniqueKeysWithValues: (0..<32).map { ($0, $0) })
    graph.withNoGrad {
      var context = Tensor<Float16>(.CPU, .HWC(1, 4, 4096))
      for row in 0..<4 {
        for col in 0..<4096 { context[0, row, col] = Float16(sin(Float(row * 4096 + col) * 0.013)) }
      }
      var reference = Tensor<Float16>(.CPU, .WC(4, 64))
      var target = Tensor<Float16>(.CPU, .NHWC(1, 2, 2, 64))
      for row in 0..<4 {
        for col in 0..<64 {
          reference[row, col] = Float16(sin(Float(row * 64 + col) * 0.03))
          target[0, row / 2, row % 2, col] = Float16(cos(Float(row * 64 + col) * 0.07))
        }
      }
      var time = Tensor<Float16>(.CPU, .WC(2, 256))
      for (row, t) in [Float(500), Float(0)].enumerated() {
        let embedding = timeEmbedding(
          timestep: t, batchSize: 1, embeddingSize: 256, maxPeriod: 10_000)
        for col in 0..<256 { time[row, col] = Float16(embedding[0, col]) }
      }
      // Identity RoPE is sufficient for comparing the two LoRA execution paths.
      var rotary = Tensor<Float>(.CPU, .NHWC(1, 8, 1, 128))
      for row in 0..<8 {
        for col in 0..<128 { rotary[0, row, 0, col] = col % 2 == 0 ? 1 : 0 }
      }
      let fixedInputs: [DynamicGraph.AnyTensor] = [
        graph.variable(context.toGPU(0)),
        graph.variable(time.toGPU(0)), graph.variable(rotary.toGPU(0)),
        graph.variable(reference.toGPU(0)),
      ]
      let targetInput = graph.variable(target.toGPU(0))
      let targetRotary = graph.variable(rotary[0..<1, 0..<4, 0..<1, 0..<128].copied().toGPU(0))
      var results = [[Tensor<Float>]]()
      // Base first proves the adapter actually changes both cached prefix and final output.
      for mode in 0..<3 {
        let separate = mode == 2
        let fixed: Model
        if separate {
          (_, fixed) = LoRAQwenImage2_1Fixed(
            Float16.self, batchSize: 1, textLength: 4,
            referenceLength: 4, timesteps: 1, channels: 4096, layers: 32,
            segments: [(4, false), (4, true)], usesFlashAttention: .scaleMerged,
            LoRAConfiguration: configuration)
        } else {
          (_, fixed) = QwenImage2_1Fixed(
            Float16.self, batchSize: 1, textLength: 4,
            referenceLength: 4, timesteps: 1, channels: 4096, layers: 32,
            segments: [(4, false), (4, true)], usesFlashAttention: .scaleMerged)
        }
        let denoiser: Model
        if separate {
          (_, denoiser) = LoRAQwenImage2_1(
            Float16.self, batchSize: 1, height: 2, width: 2,
            prefixLength: 8, channels: 4096, layers: 32, usesFlashAttention: .scaleMerged,
            LoRAConfiguration: configuration)
        } else {
          (_, denoiser) = QwenImage2_1(
            Float16.self, batchSize: 1, height: 2, width: 2,
            prefixLength: 8, channels: 4096, layers: 32, usesFlashAttention: .scaleMerged)
        }
        func load(_ model: Model) {
          graph.openStore(
            checkpoint, flags: .readOnly,
            externalStore: TensorData.externalStore(filePath: checkpoint)
          ) { store in
            if mode == 0 {
              try! store.read("dit", model: model, strict: true, codec: [.externalData])
            } else {
              LoRALoader.openStore(graph, lora: lora) { loader in
                try! store.read("dit", model: model, strict: true, codec: [.externalData]) {
                  name, dataType, format, shape in
                  if separate {
                    return loader.concatenateLoRA(
                      graph, LoRAMapping: mapping,
                      filesRequireMerge: filesRequireMerge, name: name, store: store,
                      dataType: dataType, format: format, shape: shape, of: Float16.self)
                  }
                  return loader.mergeLoRA(
                    graph, name: name, store: store, dataType: dataType,
                    shape: shape, of: Float16.self)
                }
              }
            }
          }
        }
        fixed.compile(inputs: fixedInputs)
        load(fixed)
        let conditions = fixed(inputs: fixedInputs[0], Array(fixedInputs.dropFirst()))
        let inputs: [DynamicGraph.AnyTensor] = [targetInput, targetRotary] + conditions
        denoiser.compile(inputs: inputs)
        load(denoiser)
        let output = denoiser(inputs: inputs[0], Array(inputs.dropFirst()))[0]
        results.append([
          Tensor<Float>(from: conditions[5].as(of: Float16.self).rawValue.toCPU()),
          Tensor<Float>(from: conditions[67].as(of: Float16.self).rawValue.toCPU()),
          Tensor<Float>(from: output.as(of: Float16.self).rawValue.toCPU()),
        ])
      }
      for component in 0..<3 {
        let base = results[0][component].reshaped(.C(results[0][component].shape.reduce(1, *)))
        let merged = results[1][component].reshaped(.C(base.shape[0]))
        let separate = results[2][component].reshaped(.C(base.shape[0]))
        var error: Float = 0
        var magnitude: Float = 0
        var change: Float = 0
        for i in 0..<base.shape[0] {
          XCTAssertTrue(merged[i].isFinite && separate[i].isFinite)
          error += (merged[i] - separate[i]) * (merged[i] - separate[i])
          magnitude += merged[i] * merged[i]
          change += abs(base[i] - merged[i])
        }
        let relative = sqrt(error / max(magnitude, 1e-12))
        print(
          "Qwen 2.1 LoRA component \(component): relative RMS \(relative), base delta \(change)")
        XCTAssertLessThan(relative, 0.02)
        XCTAssertGreaterThan(change, 0.001)
      }
    }
  }
}
