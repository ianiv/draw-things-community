import Foundation

extension Denoiser {
  /// Rectified-flow discretization on a logit-normal sigma schedule: at `steps + 1` evenly spaced
  /// points u from 1 to 0, sigma = sigmoid(mean + std * ndtri(u)), clamped to the range the
  /// log-SNR bounds allow, so the first sigma is just under 1 and the last is a small nonzero
  /// value rather than 0. This is Ideogram 4.6 dev's sampler, `LogitNormalSchedule` in
  /// ideogram4.6 scheduler.py (which returns the flow time t = 1 - sigma) stepped by
  /// pipeline_ideogram4_6.py `__call__` over `make_step_intervals`. The schedule is shifted with
  /// the usual flow shift `shift * s / (1 + (shift - 1) * s)` (as `LinearDiscretization` does for
  /// RF), so shift 1 samples it as trained.
  public struct LogitNormalDiscretization: Discretization {
    private let linearDiscretization: LinearDiscretization
    public let mean: Double
    public let std: Double
    /// scheduler.py `LogitNormalSchedule.logsnr_min` / `logsnr_max`.
    public static let logSNRMin: Double = -15
    public static let logSNRMax: Double = 18
    public var timesteps: Float { linearDiscretization.timesteps }
    public var objective: Objective { linearDiscretization.objective }
    public init(
      _ parameterization: Parameterization, objective: Objective, mean: Double, std: Double
    ) {
      linearDiscretization = LinearDiscretization(
        parameterization, objective: objective, timestepSpacing: .trailing)
      self.mean = mean
      self.std = std
    }

    /// The mean of Ideogram 4.6 dev's `V4_6_TURBO_12` preset (sampler_configs.py: mu 1.25,
    /// alpha 0.25) for an output of `pixels` pixels, scheduler.py `get_schedule_for_resolution`:
    /// mu + alpha * ln(pixels / 512²).
    public static func ideogram4_6Mean(pixels: Int) -> Double {
      1.25 + 0.25 * log(Double(max(pixels, 1)) / Double(512 * 512))
    }
    /// The std of the `V4_6_TURBO_12` preset (sampler_configs.py).
    public static let ideogram4_6Std: Double = 2.25

    /// The unshifted sigmas, from noise to the end, `steps + 1` of them.
    public static func sigmas(steps: Int, mean: Double, std: Double) -> [Double] {
      precondition(steps > 0)
      // Flow time t = 1 - sigma is clamped to
      // [1 / (1 + e^(logsnr_max / 2)), 1 / (1 + e^(logsnr_min / 2))].
      let lowest = 1 - 1 / (1 + exp(0.5 * logSNRMin))
      let highest = 1 - 1 / (1 + exp(0.5 * logSNRMax))
      return (0...steps).map { index in
        let u = Double(steps - index) / Double(steps)
        let sigma: Double
        if u >= 1 {
          sigma = 1
        } else if u <= 0 {
          sigma = 0
        } else {
          sigma = 1 / (1 + exp(-(mean + std * inverseNormalCDF(u))))
        }
        return min(max(sigma, lowest), highest)
      }
    }

    /// The standard normal quantile (torch.special.ndtri) for p in (0, 1): Acklam's rational
    /// approximation refined by one Halley step on erfc, accurate to about 1e-15.
    static func inverseNormalCDF(_ p: Double) -> Double {
      precondition(p > 0 && p < 1)
      let a = [
        -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
        1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00,
      ]
      let b = [
        -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
        6.680131188771972e+01, -1.328068155288572e+01,
      ]
      let c = [
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00,
      ]
      let d = [
        7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
        3.754408661907416e+00,
      ]
      let pLow = 0.02425
      var x: Double
      if p < pLow {
        let q = (-2 * log(p)).squareRoot()
        x =
          (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
          / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
      } else if p <= 1 - pLow {
        let q = p - 0.5
        let r = q * q
        x =
          (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
          / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
      } else {
        let q = (-2 * log(1 - p)).squareRoot()
        x =
          -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
          / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
      }
      let e = 0.5 * erfc(-x / 2.0.squareRoot()) - p
      let u = e * (2 * Double.pi).squareRoot() * exp(x * x / 2)
      x = x - u / (1 + x * u / 2)
      return x
    }

    public func timestep(for alphaCumprod: Double) -> Float {
      linearDiscretization.timestep(for: alphaCumprod)
    }
    public func alphaCumprod(timestep: Float, shift: Double) -> Double {
      linearDiscretization.alphaCumprod(timestep: timestep, shift: shift)
    }
    public func alphaCumprod(from sigma: Double) -> Double {
      linearDiscretization.alphaCumprod(from: sigma)
    }
    public func sigma(from alphaCumprod: Double) -> Double {
      linearDiscretization.sigma(from: alphaCumprod)
    }
    public func alphasCumprod(steps: Int, shift: Double) -> [Double] {
      guard steps > 0 else {
        return linearDiscretization.alphasCumprod(steps: steps, shift: shift)
      }
      // RF keeps alphaCumprod = 1 - sigma.
      return Self.sigmas(steps: steps, mean: mean, std: std).map { sigma in
        let shifted = shift != 1 ? shift * sigma / (1 + (shift - 1) * sigma) : sigma
        return 1 - shifted
      }
    }
  }
}
