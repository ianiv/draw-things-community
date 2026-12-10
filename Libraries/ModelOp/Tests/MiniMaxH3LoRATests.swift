import Diffusion
import Foundation
import ModelOp
import ModelZoo
import NNC
import XCTest

final class MiniMaxH3LoRATests: XCTestCase {
  private func writeAdapter(to url: URL, fused: Bool, adaLNRows: Int = 0) throws {
    var header = [String: Any]()
    var data = Data()
    func append(_ key: String, shape: [Int], values: [Float]) {
      let start = data.count
      values.withUnsafeBytes { data.append(contentsOf: $0) }
      header[key] = ["dtype": "F32", "shape": shape, "data_offsets": [start, data.count]]
    }
    func down(_ part: Int) -> [Float] {
      (0..<(2 * 5_376)).map { Float(($0 / 5_376 + 1) * (part + 1)) / 8 }
    }
    func up(_ row: Int, _ column: Int, _ part: Int) -> Float {
      Float((row % 128 + 1) * (column + 1) * (part + 1)) / 8
    }
    for (refiner, layer) in [(false, 0), (false, 49), (true, 0), (true, 1)] {
      let prefix: String
      if fused {
        prefix =
          refiner
          ? "diffusion_model.token_refiner.blocks.\(layer)" : "diffusion_model.blocks.\(layer)"
        append(
          "\(prefix).attn.qkv_proj.lora_A.weight", shape: [6, 5_376],
          values: (0..<3).flatMap { down($0) })
        var values = [Float](repeating: 0, count: 21_504 * 6)
        for part in 0..<3 {
          for row in 0..<7_168 {
            for column in 0..<2 {
              values[(part * 7_168 + row) * 6 + part * 2 + column] = up(row, column, part)
            }
          }
        }
        append("\(prefix).attn.qkv_proj.lora_B.weight", shape: [21_504, 6], values: values)
        append("\(prefix).attn.qkv_proj.alpha", shape: [], values: [6 * 0.0625])
      } else {
        prefix = refiner ? "token_refiner.refiner_blocks.\(layer)" : "transformer_blocks.\(layer)"
        for (part, name) in ["q", "k", "v"].enumerated() {
          append(
            "\(prefix).attn.to_\(name).lora_A.default.weight", shape: [2, 5_376], values: down(part)
          )
          append(
            "\(prefix).attn.to_\(name).lora_B.default.weight", shape: [7_168, 2],
            values: (0..<(7_168 * 2)).map { up($0 / 2, $0 % 2, part) })
        }
      }
      let ff = fused ? "\(prefix).mlp.fc1" : "\(prefix).ff.net.0.proj"
      let suffix = fused ? "" : ".default"
      append("\(ff).lora_A\(suffix).weight", shape: [2, 5_376], values: down(0))
      append(
        "\(ff).lora_B\(suffix).weight", shape: [28_672, 2],
        values: (0..<(28_672 * 2)).map {
          let part = $0 / (14_336 * 2)
          return up(($0 / 2) % 14_336, $0 % 2, fused ? 1 - part : part)
        })
      if fused { append("\(ff).alpha", shape: [], values: [2 * 0.0625]) }
    }
    if adaLNRows > 0 {
      // Every row of the up projection carries its 5,376-row block number, counted from 1.
      let prefix = "transformer_blocks.0.adaln_proj.linear"
      append("\(prefix).lora_A.default.weight", shape: [2, 5_376], values: down(0))
      append(
        "\(prefix).lora_B.default.weight", shape: [adaLNRows, 2],
        values: (0..<(adaLNRows * 2)).map { Float($0 / 2 / 5_376 + 1) })
    }
    var json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
    while json.count % 8 != 0 { json.append(0x20) }
    var length = UInt64(json.count).littleEndian
    var file = withUnsafeBytes(of: &length) { Data($0) }
    file.append(json)
    file.append(data)
    try file.write(to: url)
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

  func testLoKrImportKeepsFactorsPerSourceLayer() throws {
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
    func values(_ count: Int, _ base: Float) -> [Float] {
      (0..<count).map { base + Float($0 % 7) / 64 }
    }
    let source = directory.appendingPathComponent("lokr.safetensors")
    // ComfyUI's fused layers, LyCORIS's underscored diffusers names, a refiner layer under
    // ComfyUI's `model.` prefix, and a layer MiniMax H3 has no weight for, which is skipped.
    try writeSafeTensors(
      to: source,
      [
        ("diffusion_model.blocks.0.attn.qkv_proj.lokr_w1", [4, 4], values(16, 1)),
        ("diffusion_model.blocks.0.attn.qkv_proj.lokr_w2_a", [5_376, 2], values(10_752, 0.5)),
        ("diffusion_model.blocks.0.attn.qkv_proj.lokr_w2_b", [2, 1_344], values(2_688, 0.25)),
        ("diffusion_model.blocks.0.attn.qkv_proj.alpha", [], [1]),
        ("diffusion_model.blocks.0.mlp.fc1.lokr_w1", [8, 8], values(64, 2)),
        ("diffusion_model.blocks.0.mlp.fc1.lokr_w2", [3_584, 672], values(2_408_448, 0.125)),
        ("diffusion_model.blocks.0.mlp.fc1.alpha", [], [16]),
        ("lycoris_transformer_blocks_1_attn_to_q.lokr_w1_a", [4, 1], values(4, 3)),
        ("lycoris_transformer_blocks_1_attn_to_q.lokr_w1_b", [1, 4], values(4, 0.5)),
        ("lycoris_transformer_blocks_1_attn_to_q.lokr_w2", [1_792, 1_344], values(2_408_448, 0.1)),
        ("lycoris_transformer_blocks_1_attn_to_q.alpha", [], [2]),
        (
          "model.diffusion_model.token_refiner.blocks.0.attn.out_proj.lokr_w1", [8, 8],
          values(64, 1)
        ),
        (
          "model.diffusion_model.token_refiner.blocks.0.attn.out_proj.lokr_w2", [672, 896],
          values(602_112, 0.1)
        ),
        ("diffusion_model.blocks.2.attn.unknown_proj.lokr_w1", [8, 8], values(64, 1)),
        ("diffusion_model.blocks.2.attn.unknown_proj.lokr_w2", [672, 896], values(602_112, 0.1)),
        ("diffusion_model.patch_conv.lokr_w1", [4, 4], values(16, 1)),
        ("diffusion_model.patch_conv.lokr_w2", [16, 16], values(256, 0.1)),
        ("diffusion_model.patch_conv.lokr_t2", [16, 16, 3, 3], values(2_304, 0.1)),
      ])
    let graph = DynamicGraph()
    for forceVersion in [nil, ModelVersion.minimaxH3Image] {
      let filename = "\(forceVersion?.rawValue ?? "minimax_h3")-lokr.ckpt"
      let (version, embedding, _, loHa) = try LoRAImporter.import(
        downloadedFile: source.path, name: "LoKr test", filename: filename, scaleFactor: 1,
        forceVersion: forceVersion, progress: { _ in })
      XCTAssertEqual(version, forceVersion ?? .minimaxH3)
      XCTAssertFalse(embedding)
      XCTAssertFalse(loHa)
      let path = directory.appendingPathComponent(filename).path
      var tensors = [String: Tensor<Float>]()
      graph.openStore(path, flags: .readOnly) { store in
        for key in store.keys {
          tensors[key] = store.read(key).map { Tensor<Float>(from: $0) }
        }
      }
      XCTAssertEqual(
        Set(tensors.keys),
        [
          "__dit__[lokr~q+k+v~0]__w1__", "__dit__[lokr~q+k+v~0]__w2_a__",
          "__dit__[lokr~q+k+v~0]__w2_b__",
          "__dit__[lokr~gate+up~0]__w1__", "__dit__[lokr~gate+up~0]__w2__",
          "__dit__[lokr~q~1]__w1_a__", "__dit__[lokr~q~1]__w1_b__", "__dit__[lokr~q~1]__w2__",
          "__dit__[lokr~refiner_o~0]__w1__", "__dit__[lokr~refiner_o~0]__w2__",
        ])
      // alpha / rank goes on the outer factor; with both factors full there is no rank, so no
      // alpha either.
      let qkv = try XCTUnwrap(tensors["__dit__[lokr~q+k+v~0]__w1__"])
      XCTAssertEqual(qkv[1, 2], (1 + 6 / 64) * 0.5, accuracy: 1e-2)
      let fc1 = try XCTUnwrap(tensors["__dit__[lokr~gate+up~0]__w1__"])
      XCTAssertEqual(fc1[0, 3], 2 + 3 / 64, accuracy: 1e-2)
      let q = try XCTUnwrap(tensors["__dit__[lokr~q~1]__w1_a__"])
      XCTAssertEqual(q[2, 0], (3 + 2 / 64) * 2, accuracy: 1e-2)
      let qInner = try XCTUnwrap(tensors["__dit__[lokr~q~1]__w2__"])
      XCTAssertEqual(qInner[0, 5], 0.1 + 5 / 64, accuracy: 1e-2)
      let factors = LoKr.factors(graph, of: [path])
      XCTAssertEqual(
        factors["q+k+v~0"],
        [
          LoKrFactors(
            file: 0, outerRows: 4, outerColumns: 4, innerRows: 5_376, innerColumns: 1_344,
            innerRank: 2)
        ])
      XCTAssertEqual(factors["gate+up~0"]?.first?.outputCount, 28_672)
      XCTAssertEqual(factors["q~1"]?.first?.outerRank, 1)
      XCTAssertEqual(factors["refiner_o~0"]?.first?.inputCount, 7_168)
    }
    // DoRA, or a Tucker core on a layer the model adapts (a Tucker core on a convolution the model
    // doesn't have is skipped, above), can't run beside the base layer, so such a file is refused
    // rather than imported in part.
    for (name, extra, reason) in [
      (
        "tucker", ("diffusion_model.blocks.0.mlp.fc1.lokr_t2", [8, 8, 1, 1], values(64, 1)),
        LoRAImporter.UnsupportedLoKrReason.tucker
      ),
      (
        "dora", ("diffusion_model.blocks.0.mlp.fc1.dora_scale", [28_672, 1], values(28_672, 1)),
        .doRA
      ),
    ] {
      let refused = directory.appendingPathComponent("\(name).safetensors")
      try writeSafeTensors(
        to: refused,
        [
          ("diffusion_model.blocks.0.mlp.fc1.lokr_w1", [8, 8], values(64, 2)),
          ("diffusion_model.blocks.0.mlp.fc1.lokr_w2", [3_584, 672], values(2_408_448, 0.125)),
          extra,
        ])
      XCTAssertThrowsError(
        try LoRAImporter.import(
          downloadedFile: refused.path, name: name, filename: "\(name).ckpt", scaleFactor: 1,
          forceVersion: .minimaxH3, progress: { _ in }), name
      ) { error in
        guard case .unsupportedLoKr(let module, let actual)? = error as? LoRAImporter.Error else {
          XCTFail("\(name): \(error)")
          return
        }
        XCTAssertEqual(module, "diffusion_model.blocks.0.mlp.fc1", name)
        XCTAssertEqual(actual, reason, name)
      }
    }
  }

  func testFusedAndUnfusedImportPreserveUpdatesAndPartialRotary() throws {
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
    let graph = DynamicGraph()
    var imported = [[String: Tensor<Float>]]()
    for fused in [false, true] {
      let source = directory.appendingPathComponent(
        fused ? "fused.safetensors" : "split.safetensors")
      try writeAdapter(to: source, fused: fused)
      let filename = fused ? "fused.ckpt" : "split.ckpt"
      let (version, embedding, _, loHa) = try LoRAImporter.import(
        downloadedFile: source.path, name: "H3 test", filename: filename,
        scaleFactor: fused ? 1 : 0.0625, forceVersion: nil, progress: { _ in })
      XCTAssertEqual(version, .minimaxH3)
      XCTAssertFalse(embedding)
      XCTAssertFalse(loHa)
      var tensors = [String: Tensor<Float>]()
      graph.openStore(directory.appendingPathComponent(filename).path, flags: .readOnly) { store in
        for key in store.keys {
          if key.hasSuffix("__up__") || key.hasSuffix("__down__") {
            tensors[key] = store.read(key).map { Tensor<Float>(from: $0) }
          }
        }
      }
      XCTAssertEqual(tensors.count, 40)
      imported.append(tensors)
    }
    XCTAssertEqual(Set(imported[0].keys), Set(imported[1].keys))
    for (name, splitUp) in imported[0] where name.hasSuffix("__up__") {
      let downName = String(name.dropLast(6)) + "__down__"
      let splitDown = try XCTUnwrap(imported[0][downName])
      let fusedUp = try XCTUnwrap(imported[1][name])
      let fusedDown = try XCTUnwrap(imported[1][downName])
      XCTAssertEqual(Array(splitUp.shape), Array(fusedUp.shape))
      XCTAssertEqual(Array(splitDown.shape), Array(fusedDown.shape))
      XCTAssertEqual(splitUp.shape[1], 2)
      for row in 0..<splitUp.shape[0] {
        let split = splitUp[row, 0] * splitDown[0, 0] + splitUp[row, 1] * splitDown[1, 0]
        let fused = fusedUp[row, 0] * fusedDown[0, 0] + fusedUp[row, 1] * fusedDown[1, 0]
        XCTAssertEqual(split, fused, accuracy: 1e-6, name)
        let isQuery = name.contains("-q-") || name.contains("-refiner_q-")
        let isKey = name.contains("-k-") || name.contains("-refiner_k-")
        let isValue = name.contains("-v-") || name.contains("-refiner_v-")
        let part =
          isKey
          ? 1 : (isValue || name.contains("-gate-") || name.contains("-refiner_gate-") ? 2 : 0)
        let coordinate = row % 128
        let sourceRow: Int
        if (isQuery || isKey) && !name.contains("refiner") && coordinate < 96 {
          sourceRow = coordinate / 2 + (coordinate % 2) * 48
        } else {
          sourceRow = coordinate
        }
        // FFN gate has twice the up values but shares the same A.
        let multiplier =
          isQuery || isKey || isValue ? Float((part + 1) * (part + 1)) : (part == 2 ? 2 : 1)
        let expected = Float(sourceRow + 1) * 5 / 64 * 0.0625 * multiplier
        XCTAssertEqual(split, expected, accuracy: 1e-6, "\(name), row \(row)")
      }
    }
  }

  func testImageImportMatchesH3() throws {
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
    let source = directory.appendingPathComponent("split.safetensors")
    try writeAdapter(to: source, fused: false)
    let graph = DynamicGraph()
    var imported = [ModelVersion: [String: Tensor<Float>]]()
    // H3 Image shares H3's transformer, so the same adapter imports to the same weights; the
    // version has to be chosen because the keys can't tell them apart.
    for forceVersion in [nil, ModelVersion.minimaxH3Image] {
      let filename = "\(forceVersion?.rawValue ?? "minimax_h3").ckpt"
      let (version, embedding, _, loHa) = try LoRAImporter.import(
        downloadedFile: source.path, name: "H3 test", filename: filename, scaleFactor: 1,
        forceVersion: forceVersion, progress: { _ in })
      XCTAssertEqual(version, forceVersion ?? .minimaxH3)
      XCTAssertFalse(embedding)
      XCTAssertFalse(loHa)
      var tensors = [String: Tensor<Float>]()
      graph.openStore(directory.appendingPathComponent(filename).path, flags: .readOnly) { store in
        for key in store.keys {
          tensors[key] = store.read(key).map { Tensor<Float>(from: $0) }
        }
      }
      imported[version] = tensors
    }
    let h3 = try XCTUnwrap(imported[.minimaxH3])
    let image = try XCTUnwrap(imported[.minimaxH3Image])
    XCTAssertEqual(
      image.keys.filter { $0.hasSuffix("__up__") || $0.hasSuffix("__down__") }.count, 40)
    XCTAssertEqual(Set(h3.keys), Set(image.keys))
    for (name, tensor) in h3 {
      let other = try XCTUnwrap(image[name])
      XCTAssertEqual(Array(tensor.shape), Array(other.shape), name)
      XCTAssertEqual(
        tensor.withUnsafeBytes { Data($0) }, other.withUnsafeBytes { Data($0) }, name)
    }
  }

  func testImageImportDropsAudioAdaLNRows() throws {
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
    // H3 Image's checkpoint keeps the audio AdaLN rows: 3 modalities x 6 modulations.
    let source = directory.appendingPathComponent("adaln.safetensors")
    try writeAdapter(to: source, fused: false, adaLNRows: 18 * 5_376)
    let (version, _, _, _) = try LoRAImporter.import(
      downloadedFile: source.path, name: "H3 test", filename: "adaln.ckpt", scaleFactor: 1,
      forceVersion: .minimaxH3Image, progress: { _ in })
    XCTAssertEqual(version, .minimaxH3Image)
    let (fixed, _, _, _) = LoRAImporter.modelWeightsMapping(
      by: .minimaxH3Image, qkNorm: true, dualAttentionLayers: [], format: [.diffusers])
    let names = try XCTUnwrap(fixed["transformer_blocks.0.adaln_proj.linear.weight"])
    XCTAssertEqual(names.count, 12)
    let graph = DynamicGraph()
    graph.openStore(directory.appendingPathComponent("adaln.ckpt").path, flags: .readOnly) {
      store in
      // Video and text take the first 12 blocks; nothing from the audio blocks is kept.
      for (block, name) in names.enumerated() {
        guard let up = store.read("__dit__[\(name)]__up__").map({ Tensor<Float>(from: $0) })
        else {
          XCTFail("Missing \(name)")
          continue
        }
        XCTAssertEqual(Array(up.shape), [5_376, 2], name)
        XCTAssertEqual(up[0, 0], Float(block + 1), name)
        XCTAssertEqual(up[5_375, 1], Float(block + 1), name)
      }
    }
  }

  func testMappingCoversAllTurboLayers() throws {
    let (fixed, main, _, _) = LoRAImporter.modelWeightsMapping(
      by: .minimaxH3, qkNorm: true, dualAttentionLayers: [],
      format: [.diffusers, .generativeModels])
    for layer in 0..<50 {
      let q = main["transformer_blocks.\(layer).attn.to_q.weight"]!
      let fused = main["diffusion_model.blocks.\(layer).attn.qkv_proj.weight"]!
      XCTAssertEqual(q.first, fused.first)
      XCTAssertEqual(q.interleavedDimension, 96)
      XCTAssertEqual(q.interleavedIndices, [0])
      let diffusers = main["transformer_blocks.\(layer).ff.net.0.proj.weight"]!
      let comfy = main["diffusion_model.blocks.\(layer).mlp.fc1.weight"]!
      XCTAssertEqual(Array(diffusers), Array(comfy.reversed()))
      for norm in ["norm1", "norm2"] {
        let diffusers = try XCTUnwrap(main["transformer_blocks.\(layer).\(norm).weight"])
        let comfy = try XCTUnwrap(main["diffusion_model.blocks.\(layer).\(norm).weight"])
        XCTAssertEqual(Array(diffusers), Array(comfy))
      }
      for parameter in ["weight", "bias"] {
        let diffusers = try XCTUnwrap(
          fixed["transformer_blocks.\(layer).adaln_proj.linear.\(parameter)"])
        let comfy = try XCTUnwrap(
          fixed["diffusion_model.blocks.\(layer).adaln_proj.linear.\(parameter)"])
        XCTAssertEqual(diffusers.count, 18)
        XCTAssertEqual(Array(diffusers), Array(comfy))
      }
    }
    for layer in 0..<2 {
      let q = fixed["token_refiner.refiner_blocks.\(layer).attn.to_q.weight"]!
      let fused = fixed["diffusion_model.token_refiner.blocks.\(layer).attn.qkv_proj.weight"]!
      XCTAssertEqual(q.first, fused.first)
      XCTAssertTrue(q.interleavedIndices.isEmpty)
      XCTAssertTrue(fused.interleavedIndices.isEmpty)
      for norm in ["norm1", "norm2"] {
        let diffusers = try XCTUnwrap(
          fixed["token_refiner.refiner_blocks.\(layer).\(norm).weight"])
        let comfy = try XCTUnwrap(
          fixed["diffusion_model.token_refiner.blocks.\(layer).\(norm).weight"])
        XCTAssertEqual(Array(diffusers), Array(comfy))
      }
    }
  }
}
