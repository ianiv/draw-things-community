import Foundation

/// One reference of a MiniMax H3 Ref2VA run, in the order the request gave it. MiniMax's server
/// lays references out in request order (sglang `minimax_h3_packed_sequence_ref2va_blocks` in
/// packed_sequence.py, labels in text_encoding.py and presentation.py): each takes its turn on
/// the clock the generated video and audio share, and is labelled in the prompt in that order.
/// Sizes are in latents, before the transformer's 2 × 2 patches.
public enum MiniMaxH3ReferenceBlock: Equatable, Sendable {
  /// A picture: one position on the clock.
  case picture(height: Int, width: Int)
  /// A clip: one position per latent frame, spaced as the generated frames are. A clip whose
  /// sound goes in has its soundtrack's latents here; it starts with the clip and takes the
  /// longer of the two.
  case clip(latentFrames: Int, height: Int, width: Int, soundtrackLatents: Int?)
  /// An audio file: one position per latent.
  case audio(latents: Int)

  /// What a reference is, without its size: what the sampler carries down to the fixed encoder,
  /// which reads the sizes off the encoded tensors.
  public enum Kind: Equatable, Sendable {
    case picture
    case clip(sound: Bool)
    case audio
  }

  public var kind: Kind {
    switch self {
    case .picture: return .picture
    case .clip(_, _, _, let soundtrackLatents): return .clip(sound: soundtrackLatents != nil)
    case .audio: return .audio
    }
  }

  /// The prompt's labels for `kinds`, put ahead of the prompt: `<Picture i>: ` and a vision block
  /// for a picture, `<Audio j>: ` alone for an audio file (audio never goes to Qwen), and for a
  /// clip `<Video k>: ` and its sampled frames two at a time, each pair under the time it is
  /// from, half a second apart (an odd frame at the end stands alone). A clip whose sound goes in
  /// is `<Audio j>: <Video k>: `; its soundtrack shares the audio files' numbering (sglang
  /// text_encoding.py `condition_labels`). `clipSamples` is how many frames of each clip, in
  /// order, Qwen sees.
  public static func labels(_ kinds: [Kind], clipSamples: [Int]) -> String {
    var pictures = 0
    var audios = 0
    var videos = 0
    var labels = ""
    for kind in kinds {
      switch kind {
      case .picture:
        pictures += 1
        labels += "<Picture \(pictures)>: <|vision_start|><|image_pad|><|vision_end|>"
      case .audio:
        audios += 1
        labels += "<Audio \(audios)>: "
      case .clip(let sound):
        if sound {
          audios += 1
          labels += "<Audio \(audios)>: "
        }
        let samples = videos < clipSamples.count ? clipSamples[videos] : 0
        videos += 1
        labels +=
          "<Video \(videos)>: "
          + stride(from: 0, to: samples, by: 2).map {
            String(format: "<%.1f seconds>", Double($0) / 2 + ($0 + 1 < samples ? 0.25 : 0))
              + "<|vision_start|><|image_pad|><|vision_end|>"
          }.joined()
      }
    }
    return labels
  }

  /// Where `blocks` go on the clock that starts after the context (text and Qwen's vision
  /// tokens), for `MiniMaxH3RotaryEmbedding`: the visual references' rows (a picture, or one per
  /// clip latent frame) and the audio references' rows (a clip's soundtrack or an audio file),
  /// each group in request order, and where the generated video and audio start. As sglang's
  /// `minimax_h3_packed_sequence_ref2va_blocks`: a picture takes one unit; a clip takes its frames'
  /// span, or its soundtrack's length when that is longer, with the soundtrack pinned to the
  /// clip's own width grid; an audio file takes its length, pinned to the generated video's grid
  /// (`grid` nil). The rows stay grouped by modality; only their positions follow request order.
  ///
  /// The clock is fp64 as sglang's, but an audio file moves it in Float, as the engine always
  /// has, so runs with no order of their own (`[clips and pictures…, audio…]`) keep their exact
  /// positions.
  public static func layout(contextLength: Int, blocks: [MiniMaxH3ReferenceBlock]) -> (
    images: [(height: Int, width: Int, position: Float)],
    audios: [(length: Int, position: Float, grid: (height: Int, width: Int)?)],
    videoPosition: Float
  ) {
    var images = [(height: Int, width: Int, position: Float)]()
    var audios = [(length: Int, position: Float, grid: (height: Int, width: Int)?)]()
    var clock = Double(contextLength)
    for block in blocks {
      switch block {
      case .picture(let height, let width):
        images.append((height: height, width: width, position: Float(clock)))
        clock += 1
      case .clip(let latentFrames, let height, let width, let soundtrackLatents):
        let start = clock
        var frameClock = clock
        for frame in 0..<latentFrames {
          images.append((height: height, width: width, position: Float(frameClock)))
          frameClock += 5.0 / 3.0 * (frame % 5 == 0 ? 1 : 4)
        }
        if let soundtrackLatents {
          audios.append(
            (length: 2 * soundtrackLatents, position: Float(start), grid: (height, width)))
          clock = max(start + Double(soundtrackLatents), frameClock)
        } else {
          clock = frameClock
        }
      case .audio(let latents):
        let position = Float(clock)
        audios.append((length: 2 * latents, position: position, grid: nil))
        clock = Double(position + Float(latents))
      }
    }
    return (images, audios, Float(clock))
  }
}
