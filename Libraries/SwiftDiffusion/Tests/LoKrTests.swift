import Foundation
import NNC
import WeightsCache
import XCTest

@testable import Diffusion

final class LoKrTests: XCTestCase {
  private struct Factors {
    var w1: [[Float]]
    var w2: [[Float]]
    var outerRank: Int?
    var innerRank: Int?
  }

  /// SplitMix64, so every run draws the same test data and the error bounds hold the same way.
  private struct SeededGenerator: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {
      state &+= 0x9E37_79B9_7F4A_7C15
      var z = state
      z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
      z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
      return z ^ (z >> 31)
    }
  }

  private var generator = SeededGenerator(state: 1)

  private func randomMatrix(_ rows: Int, _ columns: Int, scale: Float) -> [[Float]] {
    return (0..<rows).map { _ in
      (0..<columns).map { _ in Float.random(in: -scale...scale, using: &generator) }
    }
  }

  private func product(_ a: [[Float]], _ b: [[Float]]) -> [[Float]] {
    return a.map { row in
      (0..<b[0].count).map { j in zip(row, b).reduce(0) { $0 + $1.0 * $1.1[j] } }
    }
  }

  private func tensor(_ matrix: [[Float]]) -> Tensor<Float16> {
    return Tensor<Float16>(
      matrix.flatMap { $0.map { Float16($0) } }, .CPU, .NC(matrix.count, matrix[0].count))
  }

  /// Writes the factors of one source layer the way `LoRAImporter` does, and returns W1 and W2 as
  /// the branch should see them (the low-rank ones multiplied out, rounded as stored).
  private func writeFactors(
    _ store: DynamicGraph.Store, targets: [String], layer: Int, rows: Int, columns: Int,
    outer: (Int, Int), outerRank: Int?, innerRank: Int?
  ) -> Factors {
    let (m, n) = outer
    let p = rows / m
    let q = columns / n
    precondition(m * p == rows && n * q == columns)
    func rounded(_ matrix: [[Float]]) -> [[Float]] {
      matrix.map { $0.map { Float(Float16($0)) } }
    }
    func write(_ factor: String, _ matrix: [[Float]]) -> [[Float]] {
      store.write(
        LoKr.key(modelPrefix: "dit", targets: targets, layer: layer, factor: factor),
        tensor: tensor(matrix))
      return rounded(matrix)
    }
    let w1: [[Float]]
    if let rank = outerRank {
      w1 = product(
        write("w1_a", randomMatrix(m, rank, scale: 0.5)),
        write("w1_b", randomMatrix(rank, n, scale: 0.5)))
    } else {
      w1 = write("w1", randomMatrix(m, n, scale: 0.5))
    }
    let w2: [[Float]]
    if let rank = innerRank {
      w2 = product(
        write("w2_a", randomMatrix(p, rank, scale: 0.2)),
        write("w2_b", randomMatrix(rank, q, scale: 0.2)))
    } else {
      w2 = write("w2", randomMatrix(p, q, scale: 0.2))
    }
    return Factors(w1: w1, w2: w2, outerRank: outerRank, innerRank: innerRank)
  }

  private func kronecker(_ w1: [[Float]], _ w2: [[Float]]) -> [[Float]] {
    let p = w2.count
    let q = w2[0].count
    var result = [[Float]](
      repeating: [Float](repeating: 0, count: w1[0].count * q), count: w1.count * p)
    for i in 0..<w1.count {
      for j in 0..<w1[0].count {
        for k in 0..<p {
          for l in 0..<q {
            result[i * p + k][j * q + l] = w1[i][j] * w2[k][l]
          }
        }
      }
    }
    return result
  }

  /// `ModelWeightElement`'s RoPE interleave of MiniMax H3's q and k: within each of the 56 heads
  /// of 128 rows, engine row 2j + h is source row 48h + j for the first 96.
  private func interleaved(_ matrix: [[Float]]) -> [[Float]] {
    var result = matrix
    for head in 0..<56 {
      for j in 0..<48 {
        for h in 0..<2 {
          result[head * 128 + 2 * j + h] = matrix[head * 128 + 48 * h + j]
        }
      }
    }
    return result
  }

  func testBranchMatchesKroneckerProduct() throws {
    guard DeviceKind.GPUs.count > 0 else { throw XCTSkip("Metal GPU required") }
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let graph = DynamicGraph()
    let tokens = 5
    let columns = 12
    let targets: [(name: String, count: Int)] = [("q", 7), ("k", 9), ("v", 8)]
    let rows = targets.reduce(0) { $0 + $1.count }
    for (outerRank, innerRank) in [(nil, nil), (2, nil), (nil, 3), (2, 3)] as [(Int?, Int?)] {
      let path = directory.appendingPathComponent(UUID().uuidString + ".ckpt").path
      var factors: Factors! = nil
      graph.openStore(path) { store in
        factors = writeFactors(
          store, targets: targets.map(\.name), layer: 3, rows: rows, columns: columns,
          outer: (4, 3), outerRank: outerRank, innerRank: innerRank)
      }
      let shapes = LoKr.factors(graph, of: [path])
      XCTAssertEqual(shapes.count, 1)
      XCTAssertEqual(
        shapes["q+k+v~3"],
        [
          LoKrFactors(
            file: 0, outerRows: 4, outerColumns: 3, innerRows: 6, innerColumns: 4,
            outerRank: outerRank, innerRank: innerRank)
        ])
      var configuration = LoRANetworkConfiguration(rank: 0, scale: 1, highPrecision: false)
      configuration.lokr = shapes
      let x = Input()
      let deltas = LoKr.deltas(
        x, tokens: tokens, inputCount: columns, layer: 3, targets: targets,
        configuration: configuration)
      XCTAssertEqual(Set(deltas.keys), Set(targets.map(\.name)))
      // Another layer's or another module's branch must not apply.
      XCTAssertTrue(
        LoKr.deltas(
          x, tokens: tokens, inputCount: columns, layer: 2, targets: targets,
          configuration: configuration
        ).isEmpty)
      XCTAssertTrue(
        LoKr.deltas(
          x, tokens: tokens, inputCount: columns, layer: 3, targets: [("q", 7), ("k", 9)],
          configuration: configuration
        ).isEmpty)
      let model = Model([x], targets.map { deltas[$0.name]! })
      let inputValues = randomMatrix(tokens, columns, scale: 1)
      let input = graph.variable(tensor(inputValues).reshaped(.HWC(1, tokens, columns)).toGPU(0))
      let weight: Float = 0.7
      let outputs: [Tensor<Float>] = graph.withNoGrad {
        model.compile(inputs: input)
        graph.openStore(path, flags: .readOnly) { store in
          LoRALoader.openStore(
            graph,
            lora: [
              LoRAConfiguration(
                file: path, weight: weight, version: .minimaxH3Image, isLoHa: false,
                modifier: .none, mode: .all)
            ]
          ) { loader in
            store.read("dit", model: model) { name, dataType, format, shape in
              loader.concatenateLoRA(
                graph, LoRAMapping: [:], filesRequireMerge: [:], name: name, store: store,
                dataType: dataType, format: format, shape: shape, of: Float16.self)
            }
          }
        }
        return model(inputs: input).map {
          DynamicGraph.Tensor<Float>(from: $0.as(of: Float16.self)).toCPU().rawValue
        }
      }
      let delta = kronecker(factors.w1, factors.w2)
      let roundedInput = inputValues.map { $0.map { Float(Float16($0)) } }
      var offset = 0
      var error: Float = 0
      var magnitude: Float = 0
      for (target, output) in zip(targets, outputs) {
        for t in 0..<tokens {
          for r in 0..<target.count {
            let expected =
              weight
              * zip(delta[offset + r], roundedInput[t]).reduce(0) { $0 + $1.0 * $1.1 }
            let actual = output[0, t, r]
            error += (expected - actual) * (expected - actual)
            magnitude += expected * expected
          }
        }
        offset += target.count
      }
      XCTAssertGreaterThan(magnitude, 0)
      XCTAssertLessThan(
        (error / magnitude).squareRoot(), 0.01, "\(outerRank as Any) \(innerRank as Any)")
    }
  }

  /// `interleaved` for any number of heads.
  private func interleavedHeads(_ matrix: [[Float]]) -> [[Float]] {
    var result = matrix
    for head in 0..<(matrix.count / 128) {
      for j in 0..<48 {
        for h in 0..<2 {
          result[head * 128 + 2 * j + h] = matrix[head * 128 + 48 * h + j]
        }
      }
    }
    return result
  }

  func testRoPERowOrderMatchesRuntimeReorder() throws {
    guard DeviceKind.GPUs.count > 0 else { throw XCTSkip("Metal GPU required") }
    let graph = DynamicGraph()
    let tokens = 3
    let rows = 256
    let x = Input()
    let model = Model([x], [H3InterleavedRoPEOrder(x, tokens: tokens, rows: rows)])
    let values = randomMatrix(tokens, rows, scale: 1)
    let input = graph.variable(
      Tensor<Float>(values.flatMap { $0 }, .CPU, .HWC(1, tokens, rows)).toGPU(0))
    let output: Tensor<Float> = graph.withNoGrad {
      model.compile(inputs: input)
      return model(inputs: input)[0].as(of: Float.self).toCPU().rawValue
    }
    let order = MiniMaxH3InterleavedRoPERowOrder(rows: rows)
    XCTAssertEqual(Set(order), Set(0..<rows))
    for t in 0..<tokens {
      for r in 0..<rows {
        XCTAssertEqual(output[0, t, r], values[t][order[r]], "token \(t) row \(r)")
      }
    }
    // The same order `interleaved` applies to weight rows.
    let identity = (0..<rows).map { [Float($0)] }
    XCTAssertEqual(interleavedHeads(identity).map { Int($0[0]) }, order)
  }

  /// `loKrDelta` against Kronecker products made in Swift: fused and single source layers, full
  /// and low-rank factors, two files at different weights summed, the RoPE row order on q and k
  /// only, and nothing for weights no LoKr feeds.
  func testLoKrDeltaMatchesKroneckerProduct() throws {
    guard DeviceKind.GPUs.count > 0 else { throw XCTSkip("Metal GPU required") }
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let graph = DynamicGraph()
    let columns = 12
    let counts = [
      "q": 256, "k": 256, "v": 256, "gate": 96, "up": 96, "refiner_q": 256, "refiner_k": 256,
      "refiner_v": 256,
    ]
    let pathA = directory.appendingPathComponent("a.ckpt").path
    let pathB = directory.appendingPathComponent("b.ckpt").path
    var expected = [String: [[Float]]]()
    func add(_ weight: Float, _ targets: [String], _ factors: Factors) {
      let delta = kronecker(factors.w1, factors.w2)
      var offset = 0
      for target in targets {
        let count = counts[target]!
        var slice = Array(delta[offset..<(offset + count)])
        offset += count
        if target == "q" || target == "k" { slice = interleavedHeads(slice) }
        let old =
          expected[target]
          ?? [[Float]](repeating: [Float](repeating: 0, count: columns), count: count)
        expected[target] = zip(old, slice).map { zip($0, $1).map { $0 + weight * $1 } }
      }
    }
    let (weightA, weightB): (Float, Float) = (0.7, -0.5)
    graph.openStore(pathA) { store in
      add(
        weightA, ["q", "k", "v"],
        writeFactors(
          store, targets: ["q", "k", "v"], layer: 2, rows: 768, columns: columns, outer: (8, 3),
          outerRank: nil, innerRank: 3))
      add(
        weightA, ["gate", "up"],
        writeFactors(
          store, targets: ["gate", "up"], layer: 2, rows: 192, columns: columns, outer: (4, 2),
          outerRank: 2, innerRank: nil))
      add(
        weightA, ["refiner_q", "refiner_k", "refiner_v"],
        writeFactors(
          store, targets: ["refiner_q", "refiner_k", "refiner_v"], layer: 2, rows: 768,
          columns: columns, outer: (6, 4), outerRank: nil, innerRank: nil))
      // Another layer's, which layer 2 mustn't take.
      _ = writeFactors(
        store, targets: ["q"], layer: 3, rows: 256, columns: columns, outer: (2, 2),
        outerRank: nil, innerRank: nil)
    }
    graph.openStore(pathB) { store in
      add(
        weightB, ["q"],
        writeFactors(
          store, targets: ["q"], layer: 2, rows: 256, columns: columns, outer: (16, 4),
          outerRank: 3, innerRank: 2))
    }
    let lora = [(pathA, weightA), (pathB, weightB)].map {
      LoRAConfiguration(
        file: $0.0, weight: $0.1, version: .minimaxH3Image, isLoHa: false, modifier: .none,
        mode: .all)
    }
    LoRALoader.openStore(graph, lora: lora) { loader in
      func rows(_ key: String) -> Int? {
        let parts = key.components(separatedBy: "-")
        return parts.count == 4 ? counts[String(parts[1])] : nil
      }
      for (target, count) in counts {
        let name = "__dit__[t-\(target)-2-0]"
        guard
          let delta = loader.loKrDelta(
            graph, name: name, shape: [count, columns], rows: rows)
        else {
          XCTFail("no delta for \(name)")
          continue
        }
        XCTAssertEqual(delta.shape, [count, columns])
        let reference = expected[target]!
        var error: Float = 0
        var magnitude: Float = 0
        for r in 0..<count {
          for c in 0..<columns {
            error += (delta[r, c] - reference[r][c]) * (delta[r, c] - reference[r][c])
            magnitude += reference[r][c] * reference[r][c]
          }
        }
        XCTAssertGreaterThan(magnitude, 0, target)
        XCTAssertLessThan((error / magnitude).squareRoot(), 1e-5, target)
      }
      // A cache shared by the weights of the layer gives the same deltas, and forms each fused
      // product once.
      let cache = LoKr.ProductCache()
      for target in counts.keys.sorted() {
        let name = "__dit__[t-\(target)-2-0]"
        let shape: TensorShape = [counts[target]!, columns]
        let cached = loader.loKrDelta(graph, name: name, shape: shape, rows: rows, cache: cache)
        let plain = loader.loKrDelta(graph, name: name, shape: shape, rows: rows)
        func values(_ tensor: Tensor<Float>?) -> [Float]? {
          tensor.map { t in (0..<(shape[0] * shape[1])).map { t[$0 / shape[1], $0 % shape[1]] } }
        }
        XCTAssertEqual(values(cached), values(plain), target)
      }
      XCTAssertEqual(cache.products.count, 3)
      XCTAssertNil(loader.loKrDelta(graph, name: "__dit__[t-o-2-0]", shape: [8, 12], rows: rows))
      XCTAssertNil(loader.loKrDelta(graph, name: "__dit__[t-q-2-1]", shape: [256], rows: rows))
      XCTAssertNil(
        loader.loKrDelta(graph, name: "__dit__[t-q-2-0]", shape: [256, 10], rows: rows))
    }
  }

  func testMiniMaxH3BranchMatchesMergedDelta() throws {
    guard DeviceKind.GPUs.count > 0 else { throw XCTSkip("Metal GPU required") }
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    // The base weights and inputs come from nnc's generator.
    DynamicGraph.setSeed(1)
    let graph = DynamicGraph()
    let hiddenSize = 8
    for fixed in [false, true] {
      // The stock layout (the LoRA graphs only build all 50 blocks), narrow, with one image
      // reference and no audio reference.
      func build(_ configuration: LoRANetworkConfiguration?) -> Model {
        if fixed {
          if let configuration {
            return LoRAMiniMaxH3Fixed(
              timesteps: 1, hiddenSize: hiddenSize, layers: 50, textLength: (3, 5),
              usesFlashAttention: .scale1, referenceImageCount: 1, referenceAudioCount: 0,
              LoRAConfiguration: configuration
            ).1
          }
          return MiniMaxH3Fixed(
            timesteps: 1, hiddenSize: hiddenSize, layers: 50, textLength: (3, 5),
            usesFlashAttention: .scale1, referenceImageCount: 1, referenceAudioCount: 0
          ).1
        }
        if let configuration {
          return LoRAMiniMaxH3(
            hiddenSize: hiddenSize, layers: 50, textLength: 3, audioLength: 4, videoFrames: 1,
            videoHeight: 2, videoWidth: 2, usesFlashAttention: .scale1,
            referenceImageSizes: [(2, 2)], referenceAudioLengths: [],
            LoRAConfiguration: configuration
          ).1
        }
        return MiniMaxH3(
          hiddenSize: hiddenSize, layers: 50, textLength: 3, audioLength: 4, videoFrames: 1,
          videoHeight: 2, videoWidth: 2, usesFlashAttention: .scale1,
          referenceImageSizes: [(2, 2)], referenceAudioLengths: []
        ).1
      }
      let inputs: [DynamicGraph.AnyTensor] = graph.withNoGrad {
        let shapes: [TensorShape]
        if fixed {
          shapes = [[2, 5, 5_120], [1, 3, 256], [1, 2, 2, 24]]
        } else {
          shapes =
            [[1, 2, 2, 24], [1, 4, 32], [1, 3, 8], [1, 9, 1, 128], [1, 1, 1, 8]]
            + Array(repeating: [1, 1, 8], count: 6 * 4 * 50 + 4)
        }
        return shapes.enumerated().map { index, shape in
          if !fixed && index == 2 {
            let input = graph.variable(.GPU(0), format: .NHWC, shape: shape, of: Float.self)
            input.randn(std: 0.5)
            return input
          }
          let input = graph.variable(.GPU(0), format: .NHWC, shape: shape, of: Float16.self)
          input.randn(std: 0.5)
          return input
        }
      }
      let basePath = directory.appendingPathComponent(fixed ? "fixed.ckpt" : "main.ckpt").path
      let loKrPath = directory.appendingPathComponent(fixed ? "fixed-lokr.ckpt" : "lokr.ckpt").path
      let diffPath = directory.appendingPathComponent(fixed ? "fixed-diff.ckpt" : "diff.ckpt").path
      let baseline: [Tensor<Float>] = graph.withNoGrad {
        let base = build(nil)
        let outputs = base(inputs: inputs[0], Array(inputs.dropFirst())).map {
          DynamicGraph.Tensor<Float>(from: $0).toCPU().rawValue
        }
        graph.openStore(basePath) { $0.write("dit", model: base) }
        return outputs
      }
      // Source layers in the source's row order, as the importer names them: the fused ComfyUI
      // layers in layer 0, diffusers' split ones in layer 1 (the refiner only has layer 0 here).
      let refiner = fixed ? "refiner_" : ""
      var layers: [(targets: [String], layer: Int, rows: Int, columns: Int, outer: (Int, Int))] = [
        (["q", "k", "v"].map { refiner + $0 }, 0, 21_504, hiddenSize, (112, 2)),
        ([refiner + "o"], 0, hiddenSize, 7_168, (2, 56)),
        ([refiner + "gate", refiner + "up"], 0, 28_672, hiddenSize, (7, 4)),
        ([refiner + "down"], 0, hiddenSize, 14_336, (4, 112)),
      ]
      if !fixed {
        layers += [
          (["q"], 1, 7_168, hiddenSize, (56, 4)),
          (["k"], 1, 7_168, hiddenSize, (7, 2)),
          (["v"], 1, 7_168, hiddenSize, (32, 8)),
          (["up", "gate"], 1, 28_672, hiddenSize, (112, 2)),
        ]
      }
      graph.openStore(loKrPath) { lokr in
        graph.openStore(diffPath) { diff in
          for (index, layer) in layers.enumerated() {
            let factors = writeFactors(
              lokr, targets: layer.targets, layer: layer.layer, rows: layer.rows,
              columns: layer.columns, outer: layer.outer,
              outerRank: index % 2 == 0 ? nil : 2, innerRank: index % 3 == 0 ? 3 : nil)
            let delta = kronecker(factors.w1, factors.w2)
            var offset = 0
            let count = layer.rows / layer.targets.count
            for target in layer.targets {
              var slice = Array(delta[offset..<(offset + count)])
              offset += count
              if target == "q" || target == "k" {
                slice = interleaved(slice)
              }
              diff.write("__dit__[t-\(target)-\(layer.layer)-0]", tensor: tensor(slice))
            }
          }
        }
      }
      let weight: Float = 0.7
      func run(separate: Bool) -> [Tensor<Float>] {
        let lora = [
          LoRAConfiguration(
            file: separate ? loKrPath : diffPath, weight: weight, version: .minimaxH3Image,
            isLoHa: false, modifier: .none, mode: .all)
        ]
        var configuration = LoRANetworkConfiguration(rank: 0, scale: 1, highPrecision: false)
        configuration.lokr = LoKr.factors(graph, of: [loKrPath])
        XCTAssertEqual(configuration.lokr.count, layers.count)
        return graph.withNoGrad {
          let model = build(separate ? configuration : nil)
          model.compile(inputs: inputs)
          graph.openStore(basePath, flags: .readOnly) { store in
            LoRALoader.openStore(graph, lora: lora) { loader in
              store.read("dit", model: model) { name, dataType, format, shape in
                if separate {
                  return loader.concatenateLoRA(
                    graph, LoRAMapping: [Int: Int](uniqueKeysWithValues: (0..<50).map { ($0, $0) }),
                    filesRequireMerge: [:], name: name,
                    store: store, dataType: dataType, format: format, shape: shape,
                    of: Float16.self)
                }
                return loader.mergeLoRA(
                  graph, name: name, store: store, dataType: dataType, shape: shape,
                  of: Float16.self)
              }
            }
          }
          return model(inputs: inputs[0], Array(inputs.dropFirst())).map {
            DynamicGraph.Tensor<Float>(from: $0).toCPU().rawValue
          }
        }
      }
      /// The base model with the LoKr merged into its weights by `loKrDelta`, as a merged model
      /// file has it.
      func runMergedFromLoKr() -> [Tensor<Float>] {
        let lora = [
          LoRAConfiguration(
            file: loKrPath, weight: weight, version: .minimaxH3Image, isLoHa: false,
            modifier: .none, mode: .all)
        ]
        return graph.withNoGrad {
          let model = build(nil)
          model.compile(inputs: inputs)
          graph.openStore(basePath, flags: .readOnly) { store in
            LoRALoader.openStore(graph, lora: lora) { loader in
              store.read("dit", model: model) { name, dataType, _, shape in
                guard
                  let delta = loader.loKrDelta(
                    graph, name: name, shape: shape, rows: { store.read(like: $0)?.shape[0] }),
                  let base = store.read(name, kind: .CPU)
                else { return .continue(name) }
                let sum = Functional.add(
                  left: graph.variable(Tensor<Float>(from: base)).toGPU(0),
                  right: graph.variable(delta.toGPU(0)))
                XCTAssertEqual(dataType, .Float16)
                return .final(Tensor<Float16>(from: sum.rawValue.toCPU()))
              }
            }
          }
          return model(inputs: inputs[0], Array(inputs.dropFirst())).map {
            DynamicGraph.Tensor<Float>(from: $0).toCPU().rawValue
          }
        }
      }
      let merged = run(separate: false)
      let separate = run(separate: true)
      let mergedFromLoKr = runMergedFromLoKr()
      XCTAssertEqual(mergedFromLoKr.count, separate.count)
      var loKrError = 0.0
      var loKrChanged = 0.0
      for ((a, b), baseline) in zip(zip(mergedFromLoKr, separate), baseline) {
        let count = a.shape.reduce(1, *)
        let a = a.reshaped(.C(count))
        let b = b.reshaped(.C(count))
        let baseline = baseline.reshaped(.C(count))
        for i in 0..<count {
          loKrError += Double((a[i] - b[i]) * (a[i] - b[i]))
          loKrChanged += Double((a[i] - baseline[i]) * (a[i] - baseline[i]))
        }
      }
      // A model file with the LoKr merged by `loKrDelta` runs as the LoKr beside the base does.
      XCTAssertLessThan((loKrError / loKrChanged).squareRoot(), 0.02, "fixed: \(fixed)")
      XCTAssertEqual(merged.count, separate.count)
      var error = 0.0
      var magnitude = 0.0
      var changed = 0.0
      for ((merged, separate), baseline) in zip(zip(merged, separate), baseline) {
        let count = merged.shape.reduce(1, *)
        let merged = merged.reshaped(.C(count))
        let separate = separate.reshaped(.C(count))
        let baseline = baseline.reshaped(.C(count))
        for i in 0..<count {
          error += Double((merged[i] - separate[i]) * (merged[i] - separate[i]))
          magnitude += Double(merged[i] * merged[i])
          changed += Double((merged[i] - baseline[i]) * (merged[i] - baseline[i]))
        }
      }
      XCTAssertTrue(error.isFinite && magnitude.isFinite && changed.isFinite)
      // The LoKr must move the output, and both ways must move it the same.
      XCTAssertGreaterThan((changed / magnitude).squareRoot(), 0.05, "fixed: \(fixed)")
      XCTAssertLessThan((error / changed).squareRoot(), 0.02, "fixed: \(fixed)")
    }
  }

  /// Qwen Image 2.1 runs one set of block weights over the text and reference prefix (the fixed
  /// graph, whose last block makes only K and V) and over the image tokens, so a LoKr has to run
  /// in both graphs: the branch beside the base layers must move every output as the dense delta
  /// merged into the weights does, and as `loKrDelta` forms it. Its q and k keep the source's row
  /// order, as no rotary interleave is applied to them.
  func testQwenImage2_1BranchMatchesMergedDelta() throws {
    guard DeviceKind.GPUs.count > 0 else { throw XCTSkip("Metal GPU required") }
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    DynamicGraph.setSeed(1)
    let graph = DynamicGraph()
    let channels = 128
    let layers = 3
    let (textLength, referenceLength) = (3, 4)
    let segments: [(length: Int, image: Bool)] = [(textLength, false), (referenceLength, true)]
    let prefixLength = textLength + referenceLength
    let (batchSize, height, width) = (2, 2, 2)
    typealias SourceLayer = (
      targets: [String], layer: Int, rows: Int, columns: Int, outer: (Int, Int)
    )
    // Source layers in the source's row order, as the importer names them: block 2 is the fixed
    // graph's K/V-only block, whose q only the image tokens use; layer 0 of the top-level
    // embedders and modulations; ComfyUI's fused gate_up (gate first) in block 0 and the split
    // projections in block 1.
    let sourceLayers: [SourceLayer] = [
      (["x_q"], 0, channels, channels, (4, 2)),
      (["x_k"], 2, channels, channels, (2, 4)),
      (["x_v"], 2, channels, channels, (8, 8)),
      (["x_q"], 2, channels, channels, (4, 4)),
      (["x_o"], 1, channels, channels, (2, 2)),
      (["ffn_gate_proj", "ffn_up_proj"], 0, 6 * channels, channels, (8, 2)),
      (["ffn_gate_proj"], 1, 3 * channels, channels, (4, 4)),
      (["ffn_up_proj"], 1, 3 * channels, channels, (2, 8)),
      (["ffn_down_proj"], 1, channels, 3 * channels, (4, 6)),
      (["context_embedder_0"], 0, channels, 4_096, (2, 16)),
      (["context_embedder_1"], 0, channels, channels, (4, 4)),
      (["x_embedder"], 0, channels, 64, (4, 4)),
      (["t_embedder_0"], 0, channels, 256, (2, 8)),
      (["t_embedder_1"], 0, channels, channels, (8, 4)),
      ((0..<4).map { "x_ada_ln_\($0)" }, 0, 4 * channels, channels, (8, 2)),
      (["ada_ln_0"], 0, channels, channels, (2, 4)),
      (["linear"], 0, 64, channels, (4, 4)),
    ]
    let mapping = [Int: Int](uniqueKeysWithValues: (0..<layers).map { ($0, $0) })
    func build(
      fixed: Bool, _ configuration: LoRANetworkConfiguration?, attention: FlashAttentionLevel
    ) -> Model {
      if fixed {
        if let configuration {
          return LoRAQwenImage2_1Fixed(
            Float16.self, batchSize: batchSize, textLength: textLength,
            referenceLength: referenceLength, timesteps: 1, channels: channels, layers: layers,
            segments: segments, usesFlashAttention: attention,
            LoRAConfiguration: configuration
          ).1
        }
        return QwenImage2_1Fixed(
          Float16.self, batchSize: batchSize, textLength: textLength,
          referenceLength: referenceLength, timesteps: 1, channels: channels, layers: layers,
          segments: segments, usesFlashAttention: attention
        ).1
      }
      if let configuration {
        return LoRAQwenImage2_1(
          Float16.self, batchSize: batchSize, height: height, width: width,
          prefixLength: prefixLength, channels: channels, layers: layers,
          usesFlashAttention: attention, LoRAConfiguration: configuration
        ).1
      }
      return QwenImage2_1(
        Float16.self, batchSize: batchSize, height: height, width: width,
        prefixLength: prefixLength, channels: channels, layers: layers,
        usesFlashAttention: attention
      ).1
    }
    // Base weights and inputs of both graphs, from nnc's generator. Without flash attention
    // (`.none`) the fixed graph also takes its attention mask, after the rotary embedding.
    var inputs = [Bool: [DynamicGraph.AnyTensor]]()
    var baselines = [String: [Tensor<Float>]]()
    let mask = graph.variable(
      Tensor<Float16>(
        from: QwenImage2_1AttentionMask(
          segments.map { QwenImage2_1Segment(image: $0.image, length: $0.length, sourceOffset: 0) })
      ).toGPU(0))
    func modelInputs(fixed: Bool, attention: FlashAttentionLevel) -> [DynamicGraph.AnyTensor] {
      var inputs = inputs[fixed]!
      if fixed && attention == .none { inputs.insert(mask, at: 3) }
      return inputs
    }
    func baseName(fixed: Bool, attention: FlashAttentionLevel) -> String {
      return "\(fixed ? "fixed" : "main")-\(attention)"
    }
    func basePath(fixed: Bool, attention: FlashAttentionLevel) -> String {
      let name = baseName(fixed: fixed, attention: attention)
      return directory.appendingPathComponent(name + ".ckpt").path
    }
    func outputs(_ model: Model, fixed: Bool, attention: FlashAttentionLevel) -> [Tensor<Float>] {
      let inputs = modelInputs(fixed: fixed, attention: attention)
      return model(inputs: inputs[0], Array(inputs.dropFirst())).map {
        DynamicGraph.Tensor<Float>(from: $0.as(of: Float16.self)).toCPU().rawValue
      }
    }
    for fixed in [true, false] {
      inputs[fixed] = graph.withNoGrad {
        let shapes: [(TensorShape, Bool)]
        if fixed {
          shapes = [
            ([batchSize, textLength, 4_096], false), ([2, 256], false),
            ([batchSize, prefixLength, 1, 128], true), ([referenceLength, 64], false),
          ]
        } else {
          shapes =
            [
              ([batchSize, height, width, 64], false), ([batchSize, height * width, 1, 128], true),
            ]
            + Array(repeating: ([1, channels], false), count: 5)
            + Array(
              repeating: ([batchSize, prefixLength, channels / 128, 128], false),
              count: 2 * layers)
        }
        return shapes.map { shape, isFloat -> DynamicGraph.AnyTensor in
          if isFloat {
            let input = graph.variable(.GPU(0), format: .NHWC, shape: shape, of: Float.self)
            input.randn(std: 0.5)
            return input
          }
          let input = graph.variable(.GPU(0), format: .NHWC, shape: shape, of: Float16.self)
          input.randn(std: 0.5)
          return input
        }
      }
      for attention in [FlashAttentionLevel.scaleMerged, .none] {
        baselines[baseName(fixed: fixed, attention: attention)] = graph.withNoGrad {
          let base = build(fixed: fixed, nil, attention: attention)
          base.compile(inputs: modelInputs(fixed: fixed, attention: attention))
          let result = outputs(base, fixed: fixed, attention: attention)
          graph.openStore(basePath(fixed: fixed, attention: attention)) {
            $0.write("dit", model: base)
          }
          return result
        }
      }
    }
    /// Writes `sourceLayers` as a LoKr file and as the dense deltas they make, and returns, for
    /// each graph, how far the outputs moved from the base model and how far the branch and
    /// `loKrDelta`'s merge are from the merged dense deltas, all summed over the outputs.
    func compare(
      _ sourceLayers: [SourceLayer], weight: Float, name: String,
      attention: FlashAttentionLevel = .scaleMerged
    ) -> (
      paths: (lokr: String, diff: String), deltas: [String: [[Float]]],
      results: [Bool: (changed: Double, error: Double, loKrError: Double)]
    ) {
      let loKrPath = directory.appendingPathComponent("\(name)-lokr.ckpt").path
      let diffPath = directory.appendingPathComponent("\(name)-diff.ckpt").path
      var deltas = [String: [[Float]]]()
      graph.openStore(loKrPath) { lokr in
        graph.openStore(diffPath) { diff in
          for (index, layer) in sourceLayers.enumerated() {
            let factors = writeFactors(
              lokr, targets: layer.targets, layer: layer.layer, rows: layer.rows,
              columns: layer.columns, outer: layer.outer,
              outerRank: index % 2 == 0 ? nil : 2, innerRank: index % 3 == 0 ? 3 : nil)
            let delta = kronecker(factors.w1, factors.w2)
            let count = layer.rows / layer.targets.count
            for (part, target) in layer.targets.enumerated() {
              let slice = Array(delta[(part * count)..<((part + 1) * count)])
              let key = "__dit__[t-\(target)-\(layer.layer)-0]"
              deltas[key] = slice
              diff.write(key, tensor: tensor(slice))
            }
          }
        }
      }
      var configuration = LoRANetworkConfiguration(rank: 0, scale: 1, highPrecision: false)
      configuration.lokr = LoKr.factors(graph, of: [loKrPath])
      XCTAssertEqual(configuration.lokr.count, sourceLayers.count, name)
      func lora(_ file: String) -> [LoRAConfiguration] {
        return [
          LoRAConfiguration(
            file: file, weight: weight, version: .qwenImage2_1, isLoHa: false, modifier: .none,
            mode: .all)
        ]
      }
      func run(fixed: Bool, separate: Bool) -> [Tensor<Float>] {
        return graph.withNoGrad {
          let model = build(fixed: fixed, separate ? configuration : nil, attention: attention)
          model.compile(inputs: modelInputs(fixed: fixed, attention: attention))
          graph.openStore(basePath(fixed: fixed, attention: attention), flags: .readOnly) { store in
            LoRALoader.openStore(graph, lora: lora(separate ? loKrPath : diffPath)) { loader in
              store.read("dit", model: model) { name, dataType, format, shape in
                if separate {
                  return loader.concatenateLoRA(
                    graph, LoRAMapping: mapping, filesRequireMerge: [:], name: name,
                    store: store, dataType: dataType, format: format, shape: shape,
                    of: Float16.self)
                }
                return loader.mergeLoRA(
                  graph, name: name, store: store, dataType: dataType, shape: shape,
                  of: Float16.self)
              }
            }
          }
          return outputs(model, fixed: fixed, attention: attention)
        }
      }
      /// The base model with the LoKr merged into its weights by `loKrDelta`.
      func runMergedFromLoKr(fixed: Bool) -> [Tensor<Float>] {
        return graph.withNoGrad {
          let model = build(fixed: fixed, nil, attention: attention)
          model.compile(inputs: modelInputs(fixed: fixed, attention: attention))
          graph.openStore(basePath(fixed: fixed, attention: attention), flags: .readOnly) { store in
            LoRALoader.openStore(graph, lora: lora(loKrPath)) { loader in
              store.read("dit", model: model) { name, dataType, _, shape in
                guard
                  let delta = loader.loKrDelta(
                    graph, name: name, shape: shape, rows: { store.read(like: $0)?.shape[0] }),
                  let base = store.read(name, kind: .CPU)
                else { return .continue(name) }
                let sum = Functional.add(
                  left: graph.variable(Tensor<Float>(from: base)).toGPU(0),
                  right: graph.variable(delta.toGPU(0)))
                XCTAssertEqual(dataType, .Float16)
                return .final(Tensor<Float16>(from: sum.rawValue.toCPU()))
              }
            }
          }
          return outputs(model, fixed: fixed, attention: attention)
        }
      }
      var results = [Bool: (changed: Double, error: Double, loKrError: Double)]()
      for fixed in [true, false] {
        let baseline = baselines[baseName(fixed: fixed, attention: attention)]!
        let merged = run(fixed: fixed, separate: false)
        let separate = run(fixed: fixed, separate: true)
        let mergedFromLoKr = runMergedFromLoKr(fixed: fixed)
        XCTAssertEqual(merged.count, baseline.count, name)
        XCTAssertEqual(separate.count, baseline.count, name)
        XCTAssertEqual(mergedFromLoKr.count, baseline.count, name)
        var (changed, error, loKrError) = (0.0, 0.0, 0.0)
        for (index, baseline) in baseline.enumerated() {
          let count = baseline.shape.reduce(1, *)
          let base = baseline.reshaped(.C(count))
          let merged = merged[index].reshaped(.C(count))
          let separate = separate[index].reshaped(.C(count))
          let mergedFromLoKr = mergedFromLoKr[index].reshaped(.C(count))
          for i in 0..<count {
            changed += Double((merged[i] - base[i]) * (merged[i] - base[i]))
            error += Double((merged[i] - separate[i]) * (merged[i] - separate[i]))
            loKrError += Double((merged[i] - mergedFromLoKr[i]) * (merged[i] - mergedFromLoKr[i]))
          }
        }
        XCTAssertTrue(
          changed.isFinite && error.isFinite && loKrError.isFinite, "\(name) fixed: \(fixed)")
        results[fixed] = (changed, error, loKrError)
      }
      return ((loKrPath, diffPath), deltas, results)
    }
    // All the layers at once: the outputs of both graphs (the fixed graph's five modulation tables
    // and every block's K and V, and the prediction) move, and the branch and `loKrDelta`'s merge
    // move them as the merged deltas do, also without flash attention, where the attention
    // output x_o reads is a view (transposed, then reshaped).
    // The limits are about 3x the FP16 rounding these inputs give.
    let all = compare(sourceLayers, weight: 0.7, name: "all")
    let allWithoutFlash = compare(sourceLayers, weight: 0.7, name: "all-none", attention: .none)
    for (attention, comparison) in [("scaleMerged", all), ("none", allWithoutFlash)] {
      for fixed in [true, false] {
        let (changed, error, loKrError) = comparison.results[fixed]!
        let label = "\(attention) fixed: \(fixed)"
        XCTAssertGreaterThan(changed, 0, label)
        XCTAssertLessThan((error / changed).squareRoot(), 0.02, label)
        XCTAssertLessThan((loKrError / changed).squareRoot(), 0.02, label)
      }
    }
    // Each layer alone, which the sum above could hide: a branch missing from a graph would
    // leave all of that graph's change as error. Through the attention's softmax the image tokens
    // round several times more than elsewhere.
    for (index, layer) in sourceLayers.enumerated() {
      let name = "\(layer.targets.joined(separator: "+"))~\(layer.layer)"
      let results = compare([layer], weight: 4, name: "\(index)").results
      XCTAssertGreaterThan(results.values.reduce(0) { $0 + $1.changed }, 0, name)
      let limit = ["x_q", "x_k", "x_v", "x_o"].contains(layer.targets[0]) ? 0.1 : 0.035
      for (fixed, (changed, error, loKrError)) in results where changed > 0 {
        XCTAssertLessThan((error / changed).squareRoot(), limit, "\(name) fixed: \(fixed)")
        XCTAssertLessThan((loKrError / changed).squareRoot(), limit, "\(name) fixed: \(fixed)")
      }
      // Block 2 of the fixed graph makes only K and V, so its q acts on the image tokens alone.
      if name == "x_q~2" {
        XCTAssertEqual(results[true]?.changed, 0, name)
      }
    }
    // x_o alone without flash attention, in both graphs.
    let outputProjection = try XCTUnwrap(sourceLayers.first { $0.targets == ["x_o"] })
    let withoutFlash = compare(
      [outputProjection], weight: 4, name: "x_o-none", attention: .none
    ).results
    for fixed in [true, false] {
      let (changed, error, loKrError) = try XCTUnwrap(withoutFlash[fixed])
      XCTAssertGreaterThan(changed, 0, "x_o none fixed: \(fixed)")
      XCTAssertLessThan((error / changed).squareRoot(), 0.05, "x_o none fixed: \(fixed)")
      XCTAssertLessThan((loKrError / changed).squareRoot(), 0.05, "x_o none fixed: \(fixed)")
    }
    // `loKrDelta` keeps the source's rows for x_q (128 rows, which would take MiniMax H3's RoPE
    // order were it named q), and splits the fused gate_up gate first.
    let weight: Float = 0.7
    LoRALoader.openStore(
      graph,
      lora: [
        LoRAConfiguration(
          file: all.paths.lokr, weight: weight, version: .qwenImage2_1, isLoHa: false,
          modifier: .none, mode: .all)
      ]
    ) { loader in
      let counts = [
        "x_q": channels, "ffn_gate_proj": 3 * channels, "ffn_up_proj": 3 * channels,
        "x_ada_ln_0": channels, "x_ada_ln_1": channels, "x_ada_ln_2": channels,
        "x_ada_ln_3": channels,
      ]
      func rows(_ key: String) -> Int? {
        let parts = key.components(separatedBy: "-")
        return parts.count == 4 ? counts[String(parts[1])] : nil
      }
      for (target, layer) in [
        ("x_q", 0), ("x_q", 2), ("ffn_gate_proj", 0), ("ffn_up_proj", 0), ("x_ada_ln_2", 0),
      ] {
        let name = "__dit__[t-\(target)-\(layer)-0]"
        let count = counts[target]!
        guard
          let delta = loader.loKrDelta(graph, name: name, shape: [count, channels], rows: rows),
          let reference = all.deltas[name]
        else {
          XCTFail("no delta for \(name)")
          continue
        }
        var error: Float = 0
        var magnitude: Float = 0
        for r in 0..<count {
          for c in 0..<channels {
            let expected = weight * reference[r][c]
            error += (delta[r, c] - expected) * (delta[r, c] - expected)
            magnitude += expected * expected
          }
        }
        XCTAssertGreaterThan(magnitude, 0, name)
        XCTAssertLessThan((error / magnitude).squareRoot(), 1e-5, name)
      }
    }
  }

  func testLoRAParametersAreNotCachedWithTheWeights() {
    for key in ["t-lokr~0~q+k+v~5~w1-0-0", "t-q-0-0lora_up-0-0", "t-x_q-0-0lora_down-0-0"] {
      XCTAssertTrue(WeightsCache.isLoRAParameter(key), key)
    }
    XCTAssertFalse(WeightsCache.isLoRAParameter("t-q-0-0"))
    let lora = [
      LoRAConfiguration(
        file: "a.ckpt", weight: 1, version: .minimaxH3Image, isLoHa: false, modifier: .none,
        mode: .all)
    ]
    var halved = lora
    halved[0].weight = 0.5
    var other = lora
    other[0].file = "b.ckpt"
    let keys = Set([lora, halved, other, []].map { LoRAConfiguration.weightsCacheKey($0) })
    XCTAssertEqual(keys.count, 4)
  }

  /// Follows `UNetFromNNC.compileModel` and `ModelPreloader.consumeUNet`: a model built for the
  /// same file, LoKr and weight takes over the previous model's LoKr factors instead of reading
  /// them, if that model handed them over, and any other model reads its own.
  func testWeightsCacheHandsLoKrOverToTheSameLoRAOnly() throws {
    guard DeviceKind.GPUs.count > 0 else { throw XCTSkip("Metal GPU required") }
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let graph = DynamicGraph()
    let tokens = 5
    let columns = 8
    let rows = 12
    let basePath = directory.appendingPathComponent("base.ckpt").path
    let pathA = directory.appendingPathComponent("a.ckpt").path
    let pathB = directory.appendingPathComponent("b.ckpt").path
    for path in [pathA, pathB] {
      graph.openStore(path) { store in
        _ = writeFactors(
          store, targets: ["q"], layer: 0, rows: rows, columns: columns, outer: (4, 2),
          outerRank: nil, innerRank: 2)
      }
    }
    let shapes = LoKr.factors(graph, of: [pathA])
    XCTAssertEqual(shapes, LoKr.factors(graph, of: [pathB]))
    let input = graph.variable(
      tensor(randomMatrix(tokens, columns, scale: 1)).reshaped(.HWC(1, tokens, columns)).toGPU(0))
    func build(_ lokr: [String: [LoKrFactors]]?) -> Model {
      let x = Input()
      var out = Dense(count: rows, noBias: true, name: "q")(x)
      if let lokr {
        var configuration = LoRANetworkConfiguration(rank: 0, scale: 1, highPrecision: false)
        configuration.lokr = lokr
        out =
          out
          + LoKr.deltas(
            x, tokens: tokens, inputCount: columns, layer: 0, targets: [("q", rows)],
            configuration: configuration)["q"]!
      }
      return Model([x], [out])
    }
    graph.withNoGrad {
      let base = build(nil)
      _ = base(inputs: input)
      graph.openStore(basePath) { $0.write("dit", model: base) }
    }
    func output(_ model: Model) -> [Float] {
      let y = DynamicGraph.Tensor<Float>(from: model(inputs: input)[0].as(of: Float16.self))
        .toCPU().rawValue
      return (0..<rows * tokens).map { y[0, $0 / rows, $0 % rows] }
    }
    /// One model's life: take what the cache has, read the rest, run, put it back, handing the
    /// LoKr factors over if `handsOver`.
    func run(
      _ path: String, weight: Float, cache: WeightsCache?, handsOver: Bool = true,
      stale: [(key: String, value: AnyTensor)]? = nil
    ) -> (output: [Float], handedOver: Set<String>, model: Model) {
      let lora = [
        LoRAConfiguration(
          file: path, weight: weight, version: .minimaxH3Image, isLoHa: false, modifier: .none,
          mode: .all)
      ]
      let loRAKey = LoRAConfiguration.weightsCacheKey(lora)
      return graph.withNoGrad {
        let model = build(shapes)
        model.compile(inputs: input)
        if var stale {
          model.parameters.attach(consuming: &stale)
        }
        let loadedFromWeightsCache = cache?.detach(basePath, to: model.parameters) ?? false
        let handedOver = Set(
          (cache?.detachLoRA(basePath, loRAKey: loRAKey, to: model.parameters) ?? []).map {
            "__dit__[\($0)]"
          })
        graph.openStore(basePath, flags: .readOnly) { store in
          LoRALoader.openStore(graph, lora: lora) { loader in
            store.read("dit", model: model) { name, dataType, format, shape in
              guard !handedOver.contains(name) else { return .fail }
              let result = loader.concatenateLoRA(
                graph, LoRAMapping: [0: 0], filesRequireMerge: [:], name: name, store: store,
                dataType: dataType, format: format, shape: shape, of: Float16.self)
              if case .continue = result, loadedFromWeightsCache { return .fail }
              return result
            }
          }
        }
        let result = output(model)
        cache?.attach(basePath, from: model.parameters, loRAKey: handsOver ? loRAKey : nil)
        return (result, handedOver, model)
      }
    }
    func assertEqual(
      _ a: [Float], _ b: [Float], _ message: String, file: StaticString = #filePath,
      line: UInt = #line
    ) {
      let error = zip(a, b).reduce(0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }
      let magnitude = a.reduce(0) { $0 + $1 * $1 }
      XCTAssertLessThan((error / magnitude).squareRoot(), 1e-3, message, file: file, line: line)
    }
    let freshA1 = run(pathA, weight: 1, cache: nil).output
    let freshA05 = run(pathA, weight: 0.5, cache: nil).output
    let freshB1 = run(pathB, weight: 1, cache: nil).output
    let difference = zip(freshA1, freshA05).reduce(0) { $0 + abs($1.0 - $1.1) }
    XCTAssertGreaterThan(difference, 0.1)

    let cache = WeightsCache(maxTotalCacheSize: 1 << 30, memorySubsystem: .UMA)
    let first = run(pathA, weight: 1, cache: cache)
    XCTAssertTrue(first.handedOver.isEmpty)
    assertEqual(first.output, freshA1, "first run")
    // The weights are cached under the model file without the LoKr factors.
    let cached = try XCTUnwrap(cache[basePath]).weights.map(\.key)
    XCTAssertFalse(cached.isEmpty)
    XCTAssertFalse(cached.contains(where: WeightsCache.isLoRAParameter), "\(cached)")

    // The same file and weight take the factors over.
    let second = run(pathA, weight: 1, cache: cache)
    XCTAssertEqual(second.handedOver.count, 3)
    assertEqual(second.output, freshA1, "handed over")

    // Another weight, or another file with the same shapes, reads its own.
    let halved = run(pathA, weight: 0.5, cache: cache)
    XCTAssertTrue(halved.handedOver.isEmpty)
    assertEqual(halved.output, freshA05, "other weight")
    let other = run(pathB, weight: 1, cache: cache)
    XCTAssertTrue(other.handedOver.isEmpty)
    assertEqual(other.output, freshB1, "other file")

    // Nothing is handed over once the generation is done.
    cache.removeLoRAHandover()
    let afterwards = run(pathB, weight: 1, cache: cache)
    XCTAssertTrue(afterwards.handedOver.isEmpty)
    assertEqual(afterwards.output, freshB1, "after removal")

    // A model that hands nothing over, as a generation's last pass, frees its factors.
    _ = run(pathA, weight: 1, cache: cache)
    let last = run(pathA, weight: 1, cache: cache, handsOver: false)
    XCTAssertEqual(last.handedOver.count, 3)
    assertEqual(last.output, freshA1, "last pass")
    let next = run(pathA, weight: 1, cache: cache)
    XCTAssertTrue(next.handedOver.isEmpty)
    assertEqual(next.output, freshA1, "after the last pass")

    // LoKr factors already in a model's parameters are read again over them: `loadLoKr` never
    // keeps what a parameter holds.
    let staleFactors = graph.withNoGrad {
      run(pathA, weight: 1, cache: nil).model.parameters.detach(.GPU(0)).filter {
        WeightsCache.isLoRAParameter($0.key)
      }
    }
    XCTAssertEqual(staleFactors.count, 3)
    assertEqual(
      run(pathA, weight: 0.5, cache: nil, stale: staleFactors).output, freshA05, "stale weight")
    let staleOther = graph.withNoGrad {
      run(pathA, weight: 1, cache: nil).model.parameters.detach(.GPU(0)).filter {
        WeightsCache.isLoRAParameter($0.key)
      }
    }
    assertEqual(run(pathB, weight: 1, cache: nil, stale: staleOther).output, freshB1, "stale file")
  }

  /// Follows `UNetFromNNC.compileModel` and `ModelPreloader.consumeUNet` for a LoKr, which always
  /// runs separately, beside a LoRA with a full-weight delta (`diff_b`), which merges even then:
  /// weights with the delta merged are never cached as the model file's, so a later run without
  /// LoRAs reads the file's own. Deltas for another model, or for weights this one doesn't have,
  /// merge nothing into it and leave its weights cached.
  func testWeightsWithAMergedDeltaAreNotCached() throws {
    guard DeviceKind.GPUs.count > 0 else { throw XCTSkip("Metal GPU required") }
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let graph = DynamicGraph()
    let tokens = 5
    let columns = 8
    let rows = 12
    let basePath = directory.appendingPathComponent("base.ckpt").path
    let lokrPath = directory.appendingPathComponent("lokr.ckpt").path
    let diffPath = directory.appendingPathComponent("diff.ckpt").path
    let otherPath = directory.appendingPathComponent("other.ckpt").path
    graph.openStore(lokrPath) { store in
      _ = writeFactors(
        store, targets: ["q"], layer: 0, rows: rows, columns: columns, outer: (4, 2),
        outerRank: nil, innerRank: 2)
    }
    let biasDelta = (0..<rows).map { _ in Float16(Float.random(in: 0.5...1, using: &generator)) }
    graph.openStore(diffPath) { store in
      store.write("__dit__[t-q-0-1]", tensor: Tensor<Float16>(biasDelta, .CPU, .C(rows)))
    }
    graph.openStore(otherPath) { store in
      store.write("__te2__[t-q-0-1]", tensor: Tensor<Float16>(biasDelta, .CPU, .C(rows)))
      store.write("__dit__[t-missing-0-1]", tensor: Tensor<Float16>(biasDelta, .CPU, .C(rows)))
    }
    let input = graph.variable(
      tensor(randomMatrix(tokens, columns, scale: 1)).reshaped(.HWC(1, tokens, columns)).toGPU(0))
    func build(_ lokr: [String: [LoKrFactors]]?) -> Model {
      let x = Input()
      var out = Dense(count: rows, name: "q")(x)
      if let lokr {
        var configuration = LoRANetworkConfiguration(rank: 0, scale: 1, highPrecision: false)
        configuration.lokr = lokr
        out =
          out
          + LoKr.deltas(
            x, tokens: tokens, inputCount: columns, layer: 0, targets: [("q", rows)],
            configuration: configuration)["q"]!
      }
      return Model([x], [out])
    }
    graph.withNoGrad {
      let base = build(nil)
      _ = base(inputs: input)
      graph.openStore(basePath) { $0.write("dit", model: base) }
    }
    func configuration(_ file: String) -> LoRAConfiguration {
      return LoRAConfiguration(
        file: file, weight: 1, version: .minimaxH3Image, isLoHa: false, modifier: .none,
        mode: .all)
    }
    let lokrOnly = [configuration(lokrPath)]
    let lokrAndDiff = [configuration(lokrPath), configuration(diffPath)]
    let lokrAndOther = [configuration(lokrPath), configuration(otherPath)]
    XCTAssertEqual(
      Set(
        LoRALoader.rank(graph, of: lokrAndDiff.map(\.file), modelFile: basePath)
          .filesRequireMerge.keys), [diffPath])
    let otherRequireMerge = LoRALoader.rank(
      graph, of: lokrAndOther.map(\.file), modelFile: basePath
    ).filesRequireMerge
    XCTAssertEqual(Set(otherRequireMerge.keys), [otherPath])
    XCTAssertFalse(
      LoRALoader.mergesIntoWeights(
        graph, lora: lokrAndOther, runsSeparately: true, filesRequireMerge: otherRequireMerge,
        modelFile: basePath, modelKey: "dit"))
    XCTAssertTrue(
      LoRALoader.mergesIntoWeights(
        graph, lora: lokrAndOther, runsSeparately: false, filesRequireMerge: otherRequireMerge,
        modelFile: basePath, modelKey: "dit"))
    XCTAssertTrue(
      LoRALoader.rank(graph, of: [lokrPath], modelFile: basePath).filesRequireMerge.isEmpty)
    // A model file it can't read the keys of counts a delta under the model's prefix as merged.
    XCTAssertTrue(
      LoRALoader.mergesIntoWeights(
        graph, lora: lokrAndDiff, runsSeparately: true,
        filesRequireMerge: LoRALoader.rank(graph, of: lokrAndDiff.map(\.file), modelFile: basePath)
          .filesRequireMerge,
        modelFile: directory.appendingPathComponent("missing.ckpt").path, modelKey: "dit"))
    /// One model's life: drop or take what the cache has, read the rest, run, cache it unless a
    /// LoRA was merged.
    func run(_ lora: [LoRAConfiguration], cache: WeightsCache?) -> [Float] {
      let files = lora.map(\.file)
      let lokr = LoKr.factors(graph, of: files)
      let filesRequireMerge = LoRALoader.rank(graph, of: files, modelFile: basePath)
        .filesRequireMerge
      let runsSeparately = !lokr.isEmpty
      let mergesLoRA = LoRALoader.mergesIntoWeights(
        graph, lora: lora, runsSeparately: runsSeparately, filesRequireMerge: filesRequireMerge,
        modelFile: basePath, modelKey: "dit")
      return graph.withNoGrad {
        let model = build(runsSeparately ? lokr : nil)
        model.compile(inputs: input)
        if mergesLoRA {
          _ = cache?.remove(at: basePath)
        }
        let loadedFromWeightsCache =
          !mergesLoRA && (cache?.detach(basePath, to: model.parameters) ?? false)
        graph.openStore(basePath, flags: .readOnly) { store in
          LoRALoader.openStore(graph, lora: lora) { loader in
            store.read("dit", model: model) { name, dataType, format, shape in
              guard runsSeparately else {
                return loadedFromWeightsCache ? .fail : .continue(name)
              }
              let result = loader.concatenateLoRA(
                graph, LoRAMapping: [0: 0], filesRequireMerge: filesRequireMerge, name: name,
                store: store, dataType: dataType, format: format, shape: shape, of: Float16.self)
              if case .continue = result, loadedFromWeightsCache { return .fail }
              return result
            }
          }
        }
        let y = DynamicGraph.Tensor<Float>(from: model(inputs: input)[0].as(of: Float16.self))
          .toCPU().rawValue
        if !mergesLoRA {
          cache?.attach(basePath, from: model.parameters)
        }
        return (0..<rows * tokens).map { y[0, $0 / rows, $0 % rows] }
      }
    }
    func assertEqual(
      _ a: [Float], _ b: [Float], _ message: String, file: StaticString = #filePath,
      line: UInt = #line
    ) {
      let error = zip(a, b).reduce(0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }
      let magnitude = a.reduce(0) { $0 + $1 * $1 }
      XCTAssertLessThan((error / magnitude).squareRoot(), 1e-3, message, file: file, line: line)
    }
    let plain = run([], cache: nil)
    let freshLoKr = run(lokrOnly, cache: nil)
    let freshMerged = run(lokrAndDiff, cache: nil)
    // The bias delta moves every output by at least 0.5.
    for (merged, lokr) in zip(freshMerged, freshLoKr) {
      XCTAssertGreaterThan(merged - lokr, 0.4)
    }

    let cache = WeightsCache(maxTotalCacheSize: 1 << 30, memorySubsystem: .UMA)
    assertEqual(run([], cache: cache), plain, "plain")
    XCTAssertNotNil(cache[basePath])
    assertEqual(run(lokrAndDiff, cache: cache), freshMerged, "merged")
    XCTAssertNil(cache[basePath], "merged weights cached as the model file's")
    assertEqual(run([], cache: cache), plain, "plain after merged")

    // A LoKr alone merges nothing, so the weights it ran with are still cached.
    assertEqual(run(lokrOnly, cache: cache), freshLoKr, "LoKr")
    XCTAssertNotNil(cache[basePath])
    assertEqual(run([], cache: cache), plain, "plain after LoKr")

    assertEqual(run(lokrAndOther, cache: cache), freshLoKr, "other model's deltas")
    XCTAssertNotNil(cache[basePath], "weights merging nothing not cached")
    assertEqual(run([], cache: cache), plain, "plain after other model's deltas")
  }
}
