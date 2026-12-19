# frozen_string_literal: true

require "fileutils"
require "json"

# Test-only helper that generates a tiny, spec-compliant ONNX opset 13 Encoder/Decoder
# pair + real Hugging Face `tokenizer.json` (with Unigram byte_fallback) so `rake test`
# can exercise OnnxRuntime, Tokenizers, Seq2Seq, ModelStore, and Proxy E2E offline
# without bundling a 100MB model in git.
module TinyOnnxFixture
  FLOAT = 1
  INT64 = 7
  ATTR_INT = 2

  PHRASE_REWRITES = {
    "することができます" => "できます",
    "することが可能です" => "できます",
    "を行う必要があります" => "が必要です",
    "を実行することができます" => "を実行できます",
    "を使用することができます" => "を使えます",
    "を利用することができます" => "を使えます",
    "を確認することができます" => "を確認できます",
    "重要な点として、" => ""
  }.freeze

  module_function

  def build(output_dir)
    FileUtils.mkdir_p(output_dir)

    vocab_entries, rewrite_table = build_vocab_and_rewrite_table
    vocab_size = vocab_entries.size

    write_tokenizer_json(File.join(output_dir, "tokenizer.json"), vocab_entries)

    File.write(
      File.join(output_dir, "config.json"),
      JSON.pretty_generate(
        "model_type" => "t5",
        "vocab_size" => vocab_size,
        "pad_token_id" => 0,
        "eos_token_id" => 1,
        "unk_token_id" => 2,
        "decoder_start_token_id" => 0
      )
    )

    File.binwrite(File.join(output_dir, "encoder_model.onnx"), build_encoder_onnx)
    File.binwrite(File.join(output_dir, "decoder_model.onnx"), build_decoder_onnx(vocab_size, rewrite_table))

    output_dir
  end

  def build_vocab_and_rewrite_table
    token_to_id = {
      "<pad>" => 0,
      "</s>" => 1,
      "<unk>" => 2
    }
    vocab_entries = [
      ["<pad>", 0.0],
      ["</s>", 0.0],
      ["<unk>", 0.0]
    ]

    # Add 256 SentencePiece byte-fallback tokens so ANY UTF-8 character encodes without <unk>
    256.times do |b|
      tok = format("<0x%02X>", b)
      token_to_id[tok] = vocab_entries.size
      vocab_entries << [tok, -20.0]
    end

    add_token = lambda do |tok, score|
      return if tok.empty? || token_to_id.key?(tok)

      token_to_id[tok] = vocab_entries.size
      vocab_entries << [tok, score]
    end

    PHRASE_REWRITES.each do |src, dst|
      add_token.call(src, -1.0)
      add_token.call(dst, -1.0) unless dst.empty?
    end

    rewrite_table = Array.new(vocab_entries.size) { |i| i }
    PHRASE_REWRITES.each do |src, dst|
      src_id = token_to_id[src]
      dst_id = dst.empty? ? 0 : token_to_id[dst]
      rewrite_table[src_id] = dst_id
    end

    [vocab_entries, rewrite_table]
  end

  def write_tokenizer_json(path, vocab_entries)
    tj = {
      "version" => "1.0",
      "truncation" => nil,
      "padding" => nil,
      "added_tokens" => [
        { "id" => 0, "content" => "<pad>", "single_word" => false, "lstrip" => false, "rstrip" => false, "normalized" => false, "special" => true },
        { "id" => 1, "content" => "</s>", "single_word" => false, "lstrip" => false, "rstrip" => false, "normalized" => false, "special" => true },
        { "id" => 2, "content" => "<unk>", "single_word" => false, "lstrip" => false, "rstrip" => false, "normalized" => false, "special" => true }
      ],
      "normalizer" => nil,
      "pre_tokenizer" => nil,
      "post_processor" => {
        "type" => "TemplateProcessing",
        "single" => [
          { "Sequence" => { "id" => "A", "type_id" => 0 } },
          { "SpecialToken" => { "id" => "</s>", "type_id" => 0 } }
        ],
        "pair" => [
          { "Sequence" => { "id" => "A", "type_id" => 0 } },
          { "SpecialToken" => { "id" => "</s>", "type_id" => 0 } }
        ],
        "special_tokens" => {
          "</s>" => { "id" => "</s>", "ids" => [1], "tokens" => ["</s>"] }
        }
      },
      "decoder" => {
        "type" => "Sequence",
        "decoders" => [
          { "type" => "ByteFallback" },
          { "type" => "Fuse" }
        ]
      },
      "model" => {
        "type" => "Unigram",
        "unk_id" => 2,
        "vocab" => vocab_entries,
        "byte_fallback" => true
      }
    }
    File.write(path, JSON.generate(tj))
  end

  def build_encoder_onnx
    nodes = [
      pb_node(op_type: "Cast", inputs: ["input_ids"], outputs: ["ids_f32"], attributes: [pb_attr_int("to", FLOAT)]),
      pb_node(op_type: "Unsqueeze", inputs: ["ids_f32", "axis_2"], outputs: ["last_hidden_state"])
    ]
    initializers = [pb_tensor_int64("axis_2", [1], [2])]
    inputs = [
      pb_value_info("input_ids", INT64, ["batch", "seq_len"]),
      pb_value_info("attention_mask", INT64, ["batch", "seq_len"])
    ]
    outputs = [pb_value_info("last_hidden_state", FLOAT, ["batch", "seq_len", 1])]

    pb_model(
      graph: pb_graph(name: "tiny_test_encoder", nodes: nodes, initializers: initializers, inputs: inputs, outputs: outputs),
      ir_version: 7,
      opset_version: 13
    )
  end

  def build_decoder_onnx(vocab_size, rewrite_table)
    nodes = [
      pb_node(op_type: "Cast", inputs: ["encoder_hidden_states"], outputs: ["enc_i64"], attributes: [pb_attr_int("to", INT64)]),
      pb_node(op_type: "Squeeze", inputs: ["enc_i64", "axes_0_2"], outputs: ["enc_ids_1d"]),
      pb_node(op_type: "Gather", inputs: ["rewrite_table", "enc_ids_1d"], outputs: ["mapped_ids"], attributes: [pb_attr_int("axis", 0)]),
      pb_node(op_type: "Concat", inputs: ["mapped_ids", "eos_const"], outputs: ["target_seq"], attributes: [pb_attr_int("axis", 0)]),
      pb_node(op_type: "Shape", inputs: ["input_ids"], outputs: ["dec_shape"]),
      pb_node(op_type: "Gather", inputs: ["dec_shape", "idx_1"], outputs: ["dec_len"], attributes: [pb_attr_int("axis", 0)]),
      pb_node(op_type: "Range", inputs: ["zero_scalar", "dec_len", "one_scalar"], outputs: ["positions"]),
      pb_node(op_type: "Shape", inputs: ["enc_ids_1d"], outputs: ["enc_shape"]),
      pb_node(op_type: "Gather", inputs: ["enc_shape", "idx_0"], outputs: ["max_idx"], attributes: [pb_attr_int("axis", 0)]),
      pb_node(op_type: "Min", inputs: ["positions", "max_idx"], outputs: ["clamped_pos"]),
      pb_node(op_type: "Gather", inputs: ["target_seq", "clamped_pos"], outputs: ["pred_ids"], attributes: [pb_attr_int("axis", 0)]),
      pb_node(op_type: "OneHot", inputs: ["pred_ids", "vocab_depth", "onehot_values"], outputs: ["logits_2d"], attributes: [pb_attr_int("axis", -1)]),
      pb_node(op_type: "Unsqueeze", inputs: ["logits_2d", "axis_0"], outputs: ["logits"])
    ]

    initializers = [
      pb_tensor_int64("axes_0_2", [2], [0, 2]),
      pb_tensor_int64("axis_0", [1], [0]),
      pb_tensor_int64("eos_const", [1], [1]),
      pb_tensor_int64("idx_0", [], [0]),
      pb_tensor_int64("idx_1", [], [1]),
      pb_tensor_int64("zero_scalar", [], [0]),
      pb_tensor_int64("one_scalar", [], [1]),
      pb_tensor_int64("vocab_depth", [], [vocab_size]),
      pb_tensor_float("onehot_values", [2], [0.0, 10.0]),
      pb_tensor_int64("rewrite_table", [vocab_size], rewrite_table)
    ]

    inputs = [
      pb_value_info("input_ids", INT64, ["batch", "dec_len"]),
      pb_value_info("encoder_hidden_states", FLOAT, ["batch", "enc_len", 1]),
      pb_value_info("encoder_attention_mask", INT64, ["batch", "enc_len"])
    ]
    outputs = [pb_value_info("logits", FLOAT, ["batch", "dec_len", vocab_size])]

    pb_model(
      graph: pb_graph(name: "tiny_test_decoder", nodes: nodes, initializers: initializers, inputs: inputs, outputs: outputs),
      ir_version: 7,
      opset_version: 13
    )
  end

  def encode_varint(n)
    n &= 0xFFFFFFFFFFFFFFFF if n < 0
    out = +"".b
    loop do
      byte = n & 0x7F
      n >>= 7
      if n == 0
        out << byte.chr
        break
      else
        out << (byte | 0x80).chr
      end
    end
    out
  end

  def pb_varint_field(field_num, value)
    encode_varint((field_num << 3) | 0) + encode_varint(value)
  end

  def pb_bytes_field(field_num, bytes)
    b = bytes.b
    encode_varint((field_num << 3) | 2) + encode_varint(b.bytesize) + b
  end

  def pb_string_field(field_num, str)
    pb_bytes_field(field_num, str.to_s.b)
  end

  def pb_attr_int(name, val)
    pb_string_field(1, name) + pb_varint_field(3, val) + pb_varint_field(20, ATTR_INT)
  end

  def pb_node(op_type:, inputs:, outputs:, attributes: [])
    buf = +"".b
    inputs.each { |i| buf << pb_string_field(1, i) }
    outputs.each { |o| buf << pb_string_field(2, o) }
    buf << pb_string_field(4, op_type)
    attributes.each { |a| buf << pb_bytes_field(5, a) }
    buf
  end

  def pb_tensor_int64(name, dims, values)
    buf = +"".b
    dims.each { |d| buf << pb_varint_field(1, d) }
    buf << pb_varint_field(2, INT64)
    buf << pb_string_field(8, name)
    buf << pb_bytes_field(9, values.pack("q<*"))
    buf
  end

  def pb_tensor_float(name, dims, values)
    buf = +"".b
    dims.each { |d| buf << pb_varint_field(1, d) }
    buf << pb_varint_field(2, FLOAT)
    buf << pb_string_field(8, name)
    buf << pb_bytes_field(9, values.pack("e*"))
    buf
  end

  def pb_value_info(name, elem_type, dims)
    shape_buf = +"".b
    dims.each do |d|
      dim_msg = d.is_a?(Integer) ? pb_varint_field(1, d) : pb_string_field(2, d)
      shape_buf << pb_bytes_field(1, dim_msg)
    end
    tensor_type = pb_varint_field(1, elem_type) + pb_bytes_field(2, shape_buf)
    type_proto = pb_bytes_field(1, tensor_type)
    pb_string_field(1, name) + pb_bytes_field(2, type_proto)
  end

  def pb_graph(name:, nodes:, initializers:, inputs:, outputs:)
    buf = +"".b
    nodes.each { |n| buf << pb_bytes_field(1, n) }
    buf << pb_string_field(2, name)
    initializers.each { |t| buf << pb_bytes_field(5, t) }
    inputs.each { |i| buf << pb_bytes_field(11, i) }
    outputs.each { |o| buf << pb_bytes_field(12, o) }
    buf
  end

  def pb_model(graph:, ir_version: 7, opset_version: 13)
    opset = pb_string_field(1, "") + pb_varint_field(2, opset_version)
    pb_varint_field(1, ir_version) + pb_string_field(2, "ljack-test-fixture") + pb_bytes_field(7, graph) + pb_bytes_field(8, opset)
  end
end
