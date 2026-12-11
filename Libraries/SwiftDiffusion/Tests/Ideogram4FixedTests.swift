import Diffusion
import DiffusionMappings
import Foundation
import NNC
import XCTest

/// Runs Ideogram 4.6 dev's fixed conditions on the GPU with chosen indicator embeddings and zero
/// text features and reference tokens, so every context row is a sum of known embedding rows
/// (modeling_ideogram4_6.py `Ideogram4_6Transformer.forward`).
final class Ideogram4FixedTests: XCTestCase {
  func testReferenceConditioningSumsBothIndicatorsIntoEveryToken() throws {
    let directory = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent(
      "ideogram4-fixed-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let path = directory.appendingPathComponent("weights.ckpt").path
    let textLength = 4
    let imageLength = 16
    let referenceLength = 6
    let graph = DynamicGraph()
    func rows(_ first: Float, _ second: Float) -> Tensor<FloatType> {
      Tensor<FloatType>(
        (0..<(2 * 4_608)).map { FloatType($0 < 4_608 ? first : second) }, .CPU, .WC(2, 4_608))
    }
    func constant(_ value: Float) -> Tensor<FloatType> {
      Tensor<FloatType>(Array(repeating: FloatType(value), count: 4_608), .CPU, .C(4_608))
    }
    graph.openStore(path) {
      $0.write("__dit__[t-indicator_embedding-0-0]", tensor: rows(1, 2))
      $0.write("__dit__[t-reference_indicator_embedding-0-0]", tensor: rows(10, 20))
      $0.write("__dit__[t-ref_latent_proj-0-1]", tensor: constant(100))
      $0.write("__dit__[t-llm_cond_proj-0-1]", tensor: constant(0))
    }
    let (mapper, fixed) = Ideogram4Fixed(
      timesteps: 1, hasReferenceConditioning: true, hasReferences: true)
    graph.withNoGrad {
      let text = graph.variable(.GPU(0), .HWC(1, textLength, 13 * 4_096), of: FloatType.self)
      text.full(0)
      let references = graph.variable(
        .GPU(0), .HWC(1, referenceLength, 512), of: FloatType.self)
      references.full(0)
      let inputs: [DynamicGraph.AnyTensor] = [
        text,
        graph.variable(Ideogram4IndicatorIDs(textLength: textLength, imageLength: 0).toGPU(0)),
        graph.variable(Ideogram4IndicatorIDs(textLength: 0, imageLength: imageLength).toGPU(0)),
        graph.variable(Ideogram4IndicatorIDs(textLength: imageLength, imageLength: 0).toGPU(0)),
        references,
        graph.variable(
          Ideogram4IndicatorIDs(textLength: 0, imageLength: referenceLength).toGPU(0)),
        graph.variable(
          Ideogram4IndicatorIDs(textLength: referenceLength, imageLength: 0).toGPU(0)),
        graph.variable(Ideogram4TimeEmbedding(timestep: 0.5, of: FloatType.self).toGPU(0)),
      ]
      fixed.compile(inputs: inputs)
      graph.openStore(path, flags: .readOnly) {
        $0.read("dit", model: fixed, codec: [.ezm7, .q6p, .q8p])
      }
      let outputs = fixed(inputs: text, Array(inputs[1...])).map {
        $0.as(of: FloatType.self).rawValue.toCPU()
      }
      XCTAssertEqual(outputs.count, 2 + 34 * 4 + 1)
      let context = outputs[0]
      XCTAssertEqual(Array(context.shape), [1, textLength + referenceLength, 4_608])
      for column in [0, 1_000, 4_607] {
        for row in 0..<textLength {
          // Text: image indicator 0 + reference indicator 0.
          XCTAssertEqual(Float(context[0, row, column]), 11)
        }
        for row in textLength..<(textLength + referenceLength) {
          // Reference: projection bias + image indicator 0 + reference indicator 1.
          XCTAssertEqual(Float(context[0, row, column]), 121)
        }
      }
      let imageIndicator = outputs[1]
      XCTAssertEqual(Array(imageIndicator.shape), [imageLength, 4_608])
      for row in [0, imageLength - 1] {
        // Output image: image indicator 1 + reference indicator 0.
        XCTAssertEqual(Float(imageIndicator[row, 2_000]), 12)
      }
    }
    let mapping = mapper(.generativeModels)
    XCTAssertEqual(mapping["ref_latent_proj.weight"]?.first, "t-ref_latent_proj-0-0")
    XCTAssertEqual(mapping["ref_latent_proj.bias"]?.first, "t-ref_latent_proj-0-1")
    XCTAssertEqual(
      mapping["reference_latent_indicator.weight"]?.first, "t-reference_indicator_embedding-0-0")
    XCTAssertEqual(mapping["embed_image_indicator.weight"]?.first, "t-indicator_embedding-0-0")
  }
}

extension Ideogram4FixedTests {
  /// Packs real-sized latents on the GPU, given as `FirstStage.scale` returns them: a 4-dimension
  /// alias of the contiguous 6-dimension result.
  func testReferenceTokensPackScaledLatentsOnTheGPU() {
    let graph = DynamicGraph()
    for (height, width) in [(128, 128), (96, 160)] {
      let channels = 32
      var source = Tensor<FloatType>(.CPU, .NHWC(1, height, width, channels))
      for y in 0..<height {
        for x in 0..<width {
          for c in 0..<channels {
            source[0, y, x, c] = FloatType(Float((y * 131 + x * 17 + c * 7) % 2_003) / 8)
          }
        }
      }
      graph.withNoGrad {
        let scaled = graph.variable(source.toGPU(0)).reshaped(
          format: .NHWC, shape: [1, height / 2, 2, width / 2, 2, channels]
        ).contiguous().reshaped(.NHWC(1, height, width, channels))
        let tokens = Ideogram4ReferenceTokens(scaled).rawValue.toCPU()
        let gridWidth = width / 4
        XCTAssertEqual(Array(tokens.shape), [height / 4 * gridWidth, 16 * channels])
        var mismatches = 0
        for gy in 0..<(height / 4) {
          for gx in 0..<gridWidth {
            for py in 0..<4 {
              for px in 0..<4 {
                for c in 0..<channels
                where tokens[gy * gridWidth + gx, (py * 4 + px) * channels + c]
                  != source[0, gy * 4 + py, gx * 4 + px, c]
                {
                  mismatches += 1
                }
              }
            }
          }
        }
        XCTAssertEqual(mismatches, 0, "\(height) x \(width)")
      }
    }
  }
}

extension Ideogram4FixedTests {
  /// `LoRAIdeogram4Fixed` with no LoRA layers, and with LoRA layers whose up projections are
  /// zero, gives `Ideogram4Fixed`'s outputs, from the same random weights.
  func testLoRAFixedWithoutLoRAMatchesFixedForIdeogram4_0() throws {
    try compareLoRAFixed(hasReferenceConditioning: false, hasReferences: false)
  }

  func testLoRAFixedWithoutLoRAMatchesFixedForIdeogram4_6() throws {
    try compareLoRAFixed(hasReferenceConditioning: true, hasReferences: false)
  }

  func testLoRAFixedWithoutLoRAMatchesFixedForIdeogram4_6References() throws {
    try compareLoRAFixed(hasReferenceConditioning: true, hasReferences: true)
  }

  private func compareLoRAFixed(hasReferenceConditioning: Bool, hasReferences: Bool) throws {
    let textLength = 4
    let imageLength = 16
    let referenceLength = 6
    do {
      let directory = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent(
        "ideogram4-lora-fixed-\(UUID().uuidString)")
      try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
      defer { try? FileManager.default.removeItem(at: directory) }
      let path = directory.appendingPathComponent("weights.ckpt").path
      let graph = DynamicGraph()
      graph.withNoGrad {
        var text = Tensor<FloatType>(.CPU, .HWC(1, textLength, 64))
        for i in 0..<textLength {
          for j in 0..<64 { text[0, i, j] = FloatType(sin(Float(i * 64 + j) * 0.37)) }
        }
        var references = Tensor<FloatType>(.CPU, .HWC(1, referenceLength, 512))
        for i in 0..<referenceLength {
          for j in 0..<512 {
            references[0, i, j] = FloatType(0.5 + 0.5 * cos(Float(i * 512 + j) * 0.11))
          }
        }
        var inputs: [DynamicGraph.AnyTensor] = [
          graph.variable(text.toGPU(0)),
          graph.variable(Ideogram4IndicatorIDs(textLength: textLength, imageLength: 0).toGPU(0)),
          graph.variable(Ideogram4IndicatorIDs(textLength: 0, imageLength: imageLength).toGPU(0)),
        ]
        if hasReferenceConditioning {
          inputs.append(
            graph.variable(
              Ideogram4IndicatorIDs(textLength: imageLength, imageLength: 0).toGPU(0)))
        }
        if hasReferences {
          inputs += [
            graph.variable(references.toGPU(0)),
            graph.variable(
              Ideogram4IndicatorIDs(textLength: 0, imageLength: referenceLength).toGPU(0)),
            graph.variable(
              Ideogram4IndicatorIDs(textLength: referenceLength, imageLength: 0).toGPU(0)),
          ]
        }
        inputs.append(
          graph.variable(Ideogram4TimeEmbedding(timestep: 0.5, of: FloatType.self).toGPU(0)))
        func run(_ model: Model) -> [Tensor<Float>] {
          model(inputs: inputs[0], Array(inputs[1...])).map {
            Tensor<Float>(from: $0.as(of: FloatType.self).rawValue.toCPU())
          }
        }
        let (_, fixed) = Ideogram4Fixed(
          timesteps: 1, hasReferenceConditioning: hasReferenceConditioning,
          hasReferences: hasReferences)
        // As UNetFixedEncoder runs it.
        fixed.maxConcurrency = .limit(4)
        fixed.compile(inputs: inputs)
        // The weights are those ccv initializes the model with on its first run.
        let expected = run(fixed)
        graph.openStore(path) { $0.write("dit", model: fixed) }
        XCTAssertEqual(expected.count, 2 + 34 * 4 + 1)
        let keys =
          ["ada_ln_0-3-0", "ada_ln_2-33-0", "llm_cond_proj-0-0", "t_embedding_mlp_in-0-0"]
          + (hasReferences ? ["ref_latent_proj-0-0"] : [])
        for rank in [0, 2] {
          let configuration = LoRANetworkConfiguration(
            rank: rank, scale: 1, highPrecision: false, keys: keys)
          let (_, loraFixed) = LoRAIdeogram4Fixed(
            timesteps: 1, hasReferenceConditioning: hasReferenceConditioning,
            hasReferences: hasReferences, LoRAConfiguration: configuration)
          loraFixed.maxConcurrency = .limit(4)
          loraFixed.compile(inputs: inputs)
          var loraNames = Set<String>()
          graph.openStore(path, flags: .readOnly) { store in
            store.read("dit", model: loraFixed) { name, _, format, shape in
              guard name.contains("_lora_up") || name.contains("_lora_down") else {
                return .continue(name)
              }
              loraNames.insert(name)
              var weight = Tensor<FloatType>(.CPU, format: format, shape: shape)
              let value: FloatType = name.contains("_lora_up") ? 0 : 0.01
              weight.withUnsafeMutableBytes {
                let pointer = $0.bindMemory(to: FloatType.self)
                for i in 0..<pointer.count { pointer[i] = value }
              }
              return .final(weight)
            }
          }
          let label = "references \(hasReferenceConditioning)/\(hasReferences), rank \(rank)"
          XCTAssertEqual(loraNames.count, rank == 0 ? 0 : keys.count * 2, label)
          let outputs = run(loraFixed)
          XCTAssertEqual(outputs.count, expected.count, label)
          var largest: Float = 0
          var difference: Float = 0
          for (output, reference) in zip(outputs, expected) {
            XCTAssertEqual(Array(output.shape), Array(reference.shape), label)
            let count = reference.shape.reduce(1, *)
            let flatOutput = output.reshaped(.C(count))
            let flatReference = reference.reshaped(.C(count))
            for i in 0..<count {
              XCTAssertTrue(flatOutput[i].isFinite, label)
              largest = max(largest, abs(flatReference[i]))
              difference = max(difference, abs(flatOutput[i] - flatReference[i]))
            }
          }
          XCTAssertGreaterThan(largest, 0, label)
          XCTAssertLessThanOrEqual(difference, 1e-3 * max(1, largest), label)
        }
        guard hasReferences else { return }
        // A reference-projection LoRA with every down row 0.01 and every up row 0.05 at rank 2
        // adds 0.001 times the token's sum to each of its context columns, and nothing else.
        let configuration = LoRANetworkConfiguration(
          rank: 2, scale: 1, highPrecision: false, keys: ["ref_latent_proj-0-0"])
        let (_, loraFixed) = LoRAIdeogram4Fixed(
          timesteps: 1, hasReferenceConditioning: true, hasReferences: true,
          LoRAConfiguration: configuration)
        loraFixed.maxConcurrency = .limit(4)
        loraFixed.compile(inputs: inputs)
        graph.openStore(path, flags: .readOnly) { store in
          store.read("dit", model: loraFixed) { name, _, format, shape in
            guard name.contains("_lora_up") || name.contains("_lora_down") else {
              return .continue(name)
            }
            var weight = Tensor<FloatType>(.CPU, format: format, shape: shape)
            let value: FloatType = name.contains("_lora_up") ? 0.05 : 0.01
            weight.withUnsafeMutableBytes {
              let pointer = $0.bindMemory(to: FloatType.self)
              for i in 0..<pointer.count { pointer[i] = value }
            }
            return .final(weight)
          }
        }
        let outputs = run(loraFixed)
        for (index, (output, reference)) in zip(outputs, expected).enumerated() where index != 0 {
          let count = reference.shape.reduce(1, *)
          let flatOutput = output.reshaped(.C(count))
          let flatReference = reference.reshaped(.C(count))
          for i in 0..<count {
            XCTAssertEqual(flatOutput[i], flatReference[i], accuracy: 1e-3, "output \(index)")
          }
        }
        for row in 0..<(textLength + referenceLength) {
          var tokenSum: Float = 0
          if row >= textLength {
            for j in 0..<512 { tokenSum += Float(references[0, row - textLength, j]) }
          }
          for column in [0, 1_000, 4_607] {
            let change = outputs[0][0, row, column] - expected[0][0, row, column]
            XCTAssertEqual(
              change, 0.001 * tokenSum, accuracy: 0.01 + 0.01 * abs(expected[0][0, row, column]),
              "context row \(row), column \(column)")
          }
        }
      }
    }
  }
}
