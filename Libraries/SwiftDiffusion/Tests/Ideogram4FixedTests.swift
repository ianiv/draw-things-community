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
