import Foundation
import NNC

/// One LyCORIS LoKr adapter on one source layer of a LoRA file: ΔW = kron(W1, W2), where W1
/// (outer, m × n) and W2 (inner, p × q) are each either a full matrix or a low-rank product
/// A · B. `LoRAImporter` folds alpha / rank and the import scale into W1 (or its A), so the only
/// scale left at load is the LoRA weight.
///
/// LoKr is never merged: the deltas are full rank, so merging would turn every adapted weight of
/// a quantized model back into 16-bit. It runs as a branch beside the base layer instead
/// (`LoKr.branch`), which never forms ΔW.
public struct LoKrFactors: Equatable {
  public var file: Int
  public var outerRows: Int
  public var outerColumns: Int
  public var innerRows: Int
  public var innerColumns: Int
  public var outerRank: Int?
  public var innerRank: Int?
  public init(
    file: Int, outerRows: Int, outerColumns: Int, innerRows: Int, innerColumns: Int,
    outerRank: Int? = nil, innerRank: Int? = nil
  ) {
    self.file = file
    self.outerRows = outerRows
    self.outerColumns = outerColumns
    self.innerRows = innerRows
    self.innerColumns = innerColumns
    self.outerRank = outerRank
    self.innerRank = innerRank
  }
  public var inputCount: Int { outerColumns * innerColumns }
  public var outputCount: Int { outerRows * innerRows }
}

public enum LoKr {
  /// A source layer can feed several engine weights (ComfyUI's fused MiniMax H3 `qkv_proj` feeds
  /// `q`, `k` and `v`), and a Kronecker product cannot be split along their boundaries, so the
  /// factors are stored per source layer and the engine weights it feeds are named in the key, in
  /// the source's row order: `__dit__[lokr~q+k+v~5]__w1__`.
  public static func key(modelPrefix: String, targets: [String], layer: Int, factor: String)
    -> String
  {
    return "__\(modelPrefix)__[lokr~\(groupKey(targets: targets, layer: layer))]__\(factor)__"
  }

  /// The key `LoRANetworkConfiguration.lokr` uses for one source layer.
  public static func groupKey(targets: [String], layer: Int) -> String {
    return "\(targets.joined(separator: "+"))~\(layer)"
  }

  public static func parseGroupKey(_ key: String) -> (targets: [String], layer: Int)? {
    let parts = key.components(separatedBy: "~")
    guard parts.count == 2, let layer = Int(parts[1]) else { return nil }
    return (parts[0].components(separatedBy: "+"), layer)
  }

  /// Factor shapes of every LoKr layer in `files`, keyed by `groupKey`. The file index is the
  /// file's position in `files`, which must be the order `LoRALoader.openStore` gets.
  public static func factors(
    _ graph: DynamicGraph, of files: [String], modelPrefix: String = "dit"
  ) -> [String: [LoKrFactors]] {
    var result = [String: [LoKrFactors]]()
    let head = "__\(modelPrefix)__[lokr~"
    for (index, file) in files.enumerated() {
      graph.openStore(file, flags: .readOnly) { store in
        var groups = Set<String>()
        for key in store.keys where key.hasPrefix(head) {
          guard let end = key.firstIndex(of: "]") else { continue }
          groups.insert(String(key[key.index(key.startIndex, offsetBy: head.count)..<end]))
        }
        for group in groups.sorted() {
          func shape(_ factor: String) -> TensorShape? {
            return store.read(like: "\(head)\(group)]__\(factor)__")?.shape
          }
          var factors = LoKrFactors(
            file: index, outerRows: 0, outerColumns: 0, innerRows: 0, innerColumns: 0)
          if let w1 = shape("w1"), w1.count == 2 {
            factors.outerRows = w1[0]
            factors.outerColumns = w1[1]
          } else if let a = shape("w1_a"), let b = shape("w1_b"), a.count == 2, b.count == 2,
            a[1] == b[0]
          {
            factors.outerRows = a[0]
            factors.outerColumns = b[1]
            factors.outerRank = a[1]
          } else {
            continue
          }
          if let w2 = shape("w2"), w2.count == 2 {
            factors.innerRows = w2[0]
            factors.innerColumns = w2[1]
          } else if let a = shape("w2_a"), let b = shape("w2_b"), a.count == 2, b.count == 2,
            a[1] == b[0]
          {
            factors.innerRows = a[0]
            factors.innerColumns = b[1]
            factors.innerRank = a[1]
          } else {
            continue
          }
          result[group, default: []].append(factors)
        }
      }
    }
    return result
  }

  /// The parameter name of one factor in the graph. It carries everything `LoRALoader` needs to
  /// find the tensor (file, source layer, factor), so it does not depend on occurrence numbering.
  static func parameterName(file: Int, group: String, factor: String) -> String {
    return "lokr~\(file)~\(group)~\(factor)"
  }

  /// Parses a reader name such as `__dit__[t-lokr~0~q+k+v~5~w1-0-0]` into the store key of the
  /// factor, the file index and the factor name.
  static func storeKey(forParameter name: String) -> (key: String, file: Int, factor: String)? {
    guard let open = name.range(of: "[t-lokr~"), name.hasPrefix("__") else { return nil }
    let modelPrefix = name[name.index(name.startIndex, offsetBy: 2)..<open.lowerBound]
    guard modelPrefix.hasSuffix("__") else { return nil }
    let rest = name[open.upperBound...]
    guard let dash = rest.firstIndex(of: "-") else { return nil }
    let parts = rest[..<dash].components(separatedBy: "~")
    guard parts.count == 4, let file = Int(parts[0]) else { return nil }
    let group = "\(parts[1])~\(parts[2])"
    return ("__\(modelPrefix.dropLast(2))__[lokr~\(group)]__\(parts[3])__", file, parts[3])
  }

  /// kron(W1, W2) · x for x of shape [1, tokens, n · q], without forming the product: with x
  /// viewed as X (tokens × n × q), the output viewed as (tokens × m × p) is W1 · X · W2ᵀ per token,
  /// whose row i · p + k is row (i, k) of the Kronecker product. Returns [1, tokens, m · p].
  ///
  /// W2 is applied as a dense layer over all tokens · n rows. W1 is small (LyCORIS factors of 4 to
  /// 16), so applying it as a dense layer too would be a matrix product with an inner size of n
  /// over tokens · p rows, between two transposes, which is many times slower; it is a batched
  /// product broadcast over the tokens instead, which needs no transpose.
  public static func branch(
    _ x: Model.IO, tokens: Int, factors: LoKrFactors, group: String
  ) -> Model.IO {
    let m = factors.outerRows
    let n = factors.outerColumns
    let p = factors.innerRows
    let q = factors.innerColumns
    func name(_ factor: String) -> String {
      return parameterName(file: factors.file, group: group, factor: factor)
    }
    var out = x.reshaped([tokens * n, q])
    if let rank = factors.innerRank {
      out = Dense(count: p, noBias: true, name: name("w2_a"))(
        Dense(count: rank, noBias: true, name: name("w2_b"))(out))
    } else {
      out = Dense(count: p, noBias: true, name: name("w2"))(out)
    }
    let w1: Model.IO
    if let rank = factors.outerRank {
      let a = Parameter<Float16>(.GPU(0), .HWC(1, m, rank), name: name("w1_a"))
      let b = Parameter<Float16>(.GPU(0), .HWC(1, rank, n), name: name("w1_b"))
      w1 = Matmul()(a, b)
    } else {
      w1 = Parameter<Float16>(.GPU(0), .HWC(1, m, n), name: name("w1")).io
    }
    return Matmul()(w1, out.reshaped([tokens, n, p])).reshaped([1, tokens, m * p])
  }

  /// Sums the LoKr deltas of one layer's inputs into the engine weights they feed. `targets` are
  /// the engine weights that read `x`, with their output counts; a source layer applies when every
  /// weight it names is among them and its shapes fit. Returns each target's delta, [1, tokens,
  /// count].
  ///
  /// A target of a fused source layer gets a strided view of the layer's output, meant to be added
  /// to the base layer's output: elementwise ops read it in place, while copying it out
  /// (`contiguous()`) costs several times the add on Metal. `reorder`, when given, maps a branch's
  /// output (and its row count) to the same rows in the engine's order for the targets it names,
  /// whose views are then taken from it; it runs once per branch whatever the number of targets.
  public static func deltas(
    _ x: Model.IO, tokens: Int, inputCount: Int, layer: Int,
    targets: [(name: String, count: Int)], configuration: LoRANetworkConfiguration,
    reorder: (targets: Set<String>, apply: (Model.IO, Int) -> Model.IO)? = nil
  ) -> [String: Model.IO] {
    guard !configuration.lokr.isEmpty else { return [:] }
    let counts = [String: Int](targets.map { ($0.name, $0.count) }) { v, _ in v }
    var result = [String: Model.IO]()
    for (group, list) in configuration.lokr.sorted(by: { $0.key < $1.key }) {
      guard let (names, groupLayer) = parseGroupKey(group), groupLayer == layer else { continue }
      let sizes = names.compactMap { counts[$0] }
      guard sizes.count == names.count else { continue }
      let rows = sizes.reduce(0, +)
      for factors in list {
        guard factors.inputCount == inputCount, factors.outputCount == rows else { continue }
        let y = branch(x, tokens: tokens, factors: factors, group: group)
        let reordered: Model.IO? = reorder.flatMap { reorder in
          names.contains(where: reorder.targets.contains) ? reorder.apply(y, rows) : nil
        }
        var offset = 0
        for (name, count) in zip(names, sizes) {
          let source = reorder?.targets.contains(name) == true ? reordered! : y
          let slice =
            names.count == 1
            ? source
            : source.reshaped(
              [1, tokens, count], offset: [0, 0, offset], strides: [tokens * rows, rows, 1])
          offset += count
          if let existing = result[name] {
            result[name] = existing + slice
          } else {
            result[name] = slice
          }
        }
      }
    }
    return result
  }
}

extension LoRALoader {
  /// Loads one LoKr factor (see `LoKr.parameterName`), scaled by its file's LoRA weight on the
  /// outer factor. Returns nil for any other name.
  public func loadLoKr<FloatType: TensorNumeric & BinaryFloatingPoint>(
    _ graph: DynamicGraph, name: String, shape: TensorShape, of: FloatType.Type = FloatType.self
  ) -> DynamicGraph.Store.ModelReaderResult? {
    guard let (key, file, factor) = LoKr.storeKey(forParameter: name) else { return nil }
    guard file < stores.count,
      let tensor = stores[file].1.read(key, kind: .CPU, codec: [.q6p, .q8p, .ezm7, .externalData])
    else {
      return .fail
    }
    // The outer factor is a parameter shaped [1, m, n] for the batched product.
    guard tensor.shape.reduce(1, *) == shape.reduce(1, *) else { return .fail }
    let weight = weights[file]
    let result: Tensor<FloatType>
    if weight != 1 && (factor == "w1" || factor == "w1_a") {
      result = graph.withNoGrad {
        Tensor<FloatType>(
          from: (weight * graph.variable(Tensor<Float>(from: tensor))).rawValue)
      }
    } else {
      result = Tensor<FloatType>(bfloat16SafeFrom: tensor)
    }
    return .final(result.reshaped(format: result.format, shape: shape))
  }
}
