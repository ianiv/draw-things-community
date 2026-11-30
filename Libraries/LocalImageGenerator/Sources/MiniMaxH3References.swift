import Diffusion
import NNC

/// A MiniMax H3 Ref2VA run's references in the order the request gave them, as MiniMax's sglang
/// server takes them: up to several clips (each with its soundtrack when its sound goes in),
/// pictures and audio files, labelled in the prompt and laid out on the clock in this order
/// (`MiniMaxH3ReferenceBlock`). The canvas and the pictures stay where `generate` always takes
/// them (the `image` argument and the `.shuffle` hint); the items say where each goes. Without
/// references a run takes the canvas, then the pictures, then the `.audio` hint's file.
public struct MiniMaxH3References {
  public enum Item {
    /// The `image` argument: a clip (22 frames or more), with its soundtrack when its sound goes
    /// in, or a picture.
    case canvas(soundtrack: Tensor<Float>?)
    /// The next `.shuffle` hint with a weight above 0.
    case picture
    /// A clip of 17 n + 5 frames (at least 22), put on a canvas of its own aspect ratio
    /// (`minimaxH3CanvasSize`), with its soundtrack when its sound goes in.
    case clip(Tensor<FloatType>, soundtrack: Tensor<Float>?)
    /// An audio file.
    case audio(Tensor<Float>)
  }

  /// Soundtracks and audio files are Float32 PCM in [channels, samples] order (one or two
  /// channels), at `ModelZoo.audioSampleRateForModel`, as the `.audio` hint's.
  public var items: [Item]

  public init(items: [Item]) {
    self.items = items
  }
}

/// `MiniMaxH3References` checked against the run's canvas and pictures, for the generation path.
struct MiniMaxH3ReferencePlan {
  enum Item {
    case canvasPicture
    case canvasClip(soundtrack: Tensor<Float>?)
    /// An index into the pictures with a weight above 0.
    case picture(Int)
    case clip(Tensor<FloatType>, soundtrack: Tensor<Float>?)
    case audio(Tensor<Float>)

    var kind: MiniMaxH3ReferenceBlock.Kind {
      switch self {
      case .canvasPicture, .picture: return .picture
      case .canvasClip(let soundtrack), .clip(_, let soundtrack):
        return .clip(sound: soundtrack != nil)
      case .audio: return .audio
      }
    }

    /// Its sound, when it has some: a clip's soundtrack in use or an audio file.
    var sound: Tensor<Float>? {
      switch self {
      case .canvasPicture, .picture: return nil
      case .canvasClip(let soundtrack), .clip(_, let soundtrack): return soundtrack
      case .audio(let waveform): return waveform
      }
    }
  }

  let items: [Item]
  /// The audio encoder's file, for the references' sound.
  let audioEncoderFilePath: String?

  var kinds: [MiniMaxH3ReferenceBlock.Kind] { items.map(\.kind) }
  var hasSound: Bool { items.contains { $0.sound != nil } }

  /// The plan for `references`, or nil when they don't fit the run: the canvas named once when
  /// there is one (and only then), a soundtrack only on a clip, as many pictures as the run has
  /// with a weight above 0, each clip 17 n + 5 frames (at least 22) of RGB, each sound one or
  /// two channels of samples on the CPU.
  init?(
    _ references: MiniMaxH3References, canvas: Tensor<FloatType>?, pictureCount: Int,
    audioEncoderFilePath: String?
  ) {
    func isSound(_ waveform: Tensor<Float>) -> Bool {
      waveform.kind == .CPU && waveform.shape.count == 2
        && (waveform.shape[0] == 1 || waveform.shape[0] == 2) && waveform.shape[1] > 0
    }
    var items = [Item]()
    var hasCanvas = false
    var pictures = 0
    for item in references.items {
      switch item {
      case .canvas(let soundtrack):
        guard !hasCanvas, let canvas else { return nil }
        hasCanvas = true
        if canvas.shape[0] >= 22 {
          if let soundtrack, !isSound(soundtrack) { return nil }
          items.append(.canvasClip(soundtrack: soundtrack))
        } else {
          guard soundtrack == nil else { return nil }
          items.append(.canvasPicture)
        }
      case .picture:
        guard pictures < pictureCount else { return nil }
        items.append(.picture(pictures))
        pictures += 1
      case .clip(let clip, let soundtrack):
        let shape = clip.shape
        guard shape.count == 4, shape[3] == 3, shape[0] >= 22, (shape[0] - 5) % 17 == 0,
          shape[1] > 0, shape[2] > 0
        else { return nil }
        if let soundtrack, !isSound(soundtrack) { return nil }
        items.append(.clip(clip, soundtrack: soundtrack))
      case .audio(let waveform):
        guard isSound(waveform) else { return nil }
        items.append(.audio(waveform))
      }
    }
    guard hasCanvas == (canvas != nil), pictures == pictureCount else { return nil }
    self.items = items
    self.audioEncoderFilePath = audioEncoderFilePath
  }
}
