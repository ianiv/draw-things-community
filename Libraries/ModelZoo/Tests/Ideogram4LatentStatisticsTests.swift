import Diffusion
import ModelZoo
import XCTest

/// `FirstStage` applies a 32-channel model's latent statistics per (channel, row, column) of each
/// 2 x 2 latent patch, index `c * 4 + py * 2 + px`. Ideogram 4's must give each position the value
/// latent_norm.py lists at `py * 64 + px * 32 + c`.
final class Ideogram4LatentStatisticsTests: XCTestCase {
  func testIdeogram4StatisticsFollowLatentNormPositions() throws {
    let file = "ideogram4-latent-statistics-test.ckpt"
    ModelZoo.overrideMapping[file] = ModelZoo.Specification(
      name: "Ideogram 4", file: file, prefix: "", version: .ideogram4)
    defer { ModelZoo.overrideMapping[file] = nil }
    let scaling = ModelZoo.latentsScalingForModel(file)
    let mean = try XCTUnwrap(scaling.mean)
    let std = try XCTUnwrap(scaling.std)
    XCTAssertEqual(mean.count, 128)
    XCTAssertEqual(std.count, 128)
    // (py, px, c) with latent_norm.py's LATENT_SHIFT and LATENT_SCALE at py * 64 + px * 32 + c.
    let cases: [((Int, Int, Int), Float, Float)] = [
      ((0, 0, 0), 0.01984364, 1.63933691), ((0, 1, 0), 0.02583857, 1.63487607),
      ((1, 0, 0), 0.01924137, 1.64710857), ((1, 1, 31), -0.01760592, 1.68533454),
      ((0, 0, 5), -0.15979549, 1.69059584), ((1, 0, 17), -0.03153528, 1.65932006),
    ]
    for ((row, column, channel), shift, scale) in cases {
      let index = channel * 4 + row * 2 + column
      XCTAssertEqual(mean[index], shift, "\((row, column, channel))")
      XCTAssertEqual(std[index], scale, "\((row, column, channel))")
    }
  }

  func testFlux2StatisticsKeepTheirOrder() throws {
    let file = "flux2-latent-statistics-test.ckpt"
    ModelZoo.overrideMapping[file] = ModelZoo.Specification(
      name: "FLUX.2", file: file, prefix: "", version: .flux2)
    defer { ModelZoo.overrideMapping[file] = nil }
    let mean = try XCTUnwrap(ModelZoo.latentsScalingForModel(file).mean)
    XCTAssertEqual(
      Array(mean[0..<4]), [-6.76177666e-02, -7.15223551e-02, -7.53413364e-02, -7.44939372e-02])
  }
}
