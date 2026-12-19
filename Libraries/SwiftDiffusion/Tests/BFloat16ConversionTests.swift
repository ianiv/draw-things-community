import Diffusion
import NNC
import XCTest

final class BFloat16ConversionTests: XCTestCase {
  // LoRA merges and store reads convert BFloat16 weights straight to Float16 on the CPU
  // (ccv's ccv_bfloat_to_half_precision); each value must come out as the Float32 route gives it.
  func testBFloat16ToFloat16PreservesValues() {
    let values: [Float] = [0, 1, -1, 0.5, -0.25, 3.140625, 1024, -0.0078125, 65280, 1e-3]
    let bf16 = Tensor<BFloat16>(
      from: Tensor<Float32>(values, .CPU, .C(values.count)))
    let expected = Tensor<Float32>(from: bf16)
    let half = Tensor<Float16>(from: bf16)
    XCTAssertEqual(half.dataType, .Float16)
    for i in 0..<values.count {
      XCTAssertEqual(Float(half[i]), Float(Float16(expected[i])), "index \(i)")
    }
  }

  func testBFloat16ToFloat16MatchesFloat32Route() {
    let values: [Float] = (0..<4096).map { Float($0 - 2048) * 0.013 + Float($0 % 7) * 1e-4 }
    let bf16 = Tensor<BFloat16>(
      from: Tensor<Float32>(values, .CPU, .C(values.count)))
    let expected = Tensor<Float16>(from: Tensor<Float32>(from: bf16))
    let half = Tensor<Float16>(from: bf16)
    for i in 0..<values.count {
      XCTAssertEqual(half[i].bitPattern, expected[i].bitPattern, "index \(i)")
    }
  }
}
