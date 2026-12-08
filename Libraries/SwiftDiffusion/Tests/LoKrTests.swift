import Foundation
import NNC
import XCTest

@testable import Diffusion

final class LoKrTests: XCTestCase {
  private struct Factors {
    var w1: [[Float]]
    var w2: [[Float]]
    var outerRank: Int?
    var innerRank: Int?
  }

  private var generator = SystemRandomNumberGenerator()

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

  func testMiniMaxH3BranchMatchesMergedDelta() throws {
    guard DeviceKind.GPUs.count > 0 else { throw XCTSkip("Metal GPU required") }
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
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
      let merged = run(separate: false)
      let separate = run(separate: true)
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
}
