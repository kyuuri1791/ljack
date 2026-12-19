# frozen_string_literal: true

require "fileutils"
require "json"

module Ljack
  module Onnx
    # Pure Ruby ONNX protobuf generator that writes a small, spec-compliant
    # Encoder-Decoder ONNX model pair (`encoder_model.onnx` + `decoder_model.onnx`)
    # plus `simple_vocab.json` and `config.json`.
    #
    # No Python or external downloads required: lets you immediately exercise
    # `OnnxRuntime::InferenceSession` and the Pure Ruby Seq2Seq decoding loop locally.
    module DemoModelBuilder
      # ONNX TensorProto DataType enum values
      FLOAT = 1
      INT64 = 7

      # AttributeProto AttributeType enum values
      ATTR_INT = 2

      # Demo vocabulary: includes common Claude translationese phrases, their natural forms,
      # and Japanese/ASCII characters for fallback tokenization.
      PHRASE_REWRITES = {
        "することができます" => "できます",
        "することが可能です" => "できます",
        "を行う必要があります" => "が必要です",
        "を実行することができます" => "を実行できます",
        "を使用することができます" => "を使えます",
        "を利用することができます" => "を使えます",
        "を確認することができます" => "を確認できます",
        "という点において" => "の点で",
        "に関して言えば" => "については",
        "であるため、" => "なので、",
        "重要な点として、" => "",
        "注目すべきは、" => ""
      }.freeze

      module_function

      def build(output_dir)
        FileUtils.mkdir_p(output_dir)

        vocab, rewrite_table = build_vocab_and_rewrite_table
        vocab_size = vocab.size

        File.write(
          File.join(output_dir, "simple_vocab.json"),
          JSON.pretty_generate(
            "token_to_id" => vocab,
            "special_ids" => [0, 1, 2],
            "pad_token_id" => 0,
            "eos_token_id" => 1,
            "unk_token_id" => 2
          )
        )

        File.write(
          File.join(output_dir, "config.json"),
          JSON.pretty_generate(
            "model_type" => "t5",
            "vocab_size" => vocab_size,
            "pad_token_id" => 0,
            "eos_token_id" => 1,
            "unk_token_id" => 2,
            "decoder_start_token_id" => 0,
            "ljack_demo" => true
          )
        )

        File.binwrite(File.join(output_dir, "encoder_model.onnx"), build_encoder_onnx)
        File.binwrite(File.join(output_dir, "decoder_model.onnx"), build_decoder_onnx(vocab_size, rewrite_table))

        output_dir
      end

      def build_vocab_and_rewrite_table
        vocab = {
          "<pad>" => 0,
          "</s>" => 1,
          "<unk>" => 2
        }

        add_token = lambda do |tok|
          return if tok.empty? || vocab.key?(tok)

          vocab[tok] = vocab.size
        end

        PHRASE_REWRITES.each do |src, dst|
          add_token.call(src)
          add_token.call(dst) unless dst.empty?
        end

        # Add common demo characters (hiragana, katakana, punctuation, digits, ASCII, common kanji)
        sample_chars = [
          *"ぁ".."ん",
          *"ァ".."ン",
          *"0".."9",
          *"a".."z",
          *"A".."Z",
          *" 、。！？「」『』（）・：；ー…,.!?()-_/:+=[]{}<>\"' \t\n".chars,
          *"日本語文章確認実行使用利用必要可能作成取得設定変換処理結果出力入力構成並列推論速度改善簡単自然表現接続詞段落画面表示保存履歴機能追加削除変更更新開始終了成功失敗問題解決方法例次上左下右前後内外大小長短多少新旧高低強弱早遅重要注目結論概要詳細説明質問回答依頼対応".chars
        ]
        sample_chars.each { |ch| add_token.call(ch) }

        rewrite_table = Array.new(vocab.size) { |i| i }
        PHRASE_REWRITES.each do |src, dst|
          src_id = vocab[src]
          dst_id = dst.empty? ? 0 : vocab[dst] # map deleted filler to <pad> (skipped on decode)
          rewrite_table[src_id] = dst_id
        end

        [vocab, rewrite_table]
      end

      # Encoder:
      #   inputs:  input_ids: int64[batch, seq_len], attention_mask: int64[batch, seq_len]
      #   outputs: last_hidden_state: float32[batch, seq_len, 1]
      def build_encoder_onnx
        nodes = [
          pb_node(
            op_type: "Cast",
            inputs: ["input_ids"],
            outputs: ["ids_f32"],
            attributes: [pb_attr_int("to", FLOAT)]
          ),
          pb_node(
            op_type: "Unsqueeze",
            inputs: ["ids_f32", "axis_2"],
            outputs: ["last_hidden_state"]
          )
        ]

        initializers = [
          pb_tensor_int64("axis_2", [1], [2])
        ]

        inputs = [
          pb_value_info("input_ids", INT64, ["batch", "seq_len"]),
          pb_value_info("attention_mask", INT64, ["batch", "seq_len"])
        ]

        outputs = [
          pb_value_info("last_hidden_state", FLOAT, ["batch", "seq_len", 1])
        ]

        graph = pb_graph(
          name: "ljack_demo_encoder",
          nodes: nodes,
          initializers: initializers,
          inputs: inputs,
          outputs: outputs
        )

        pb_model(graph: graph, ir_version: 7, opset_version: 13)
      end

      # Decoder:
      #   inputs:  input_ids: int64[batch, dec_len]
      #            encoder_hidden_states: float32[batch, enc_len, 1]
      #            encoder_attention_mask: int64[batch, enc_len]
      #   outputs: logits: float32[batch, dec_len, vocab_size]
      def build_decoder_onnx(vocab_size, rewrite_table)
        nodes = [
          # 1. Cast encoder_hidden_states back to int64 token IDs and squeeze to 1D [enc_len]
          pb_node(
            op_type: "Cast",
            inputs: ["encoder_hidden_states"],
            outputs: ["enc_i64"],
            attributes: [pb_attr_int("to", INT64)]
          ),
          pb_node(
            op_type: "Squeeze",
            inputs: ["enc_i64", "axes_0_2"],
            outputs: ["enc_ids_1d"]
          ),
          # 2. Rewrite tokens via initializer lookup table
          pb_node(
            op_type: "Gather",
            inputs: ["rewrite_table", "enc_ids_1d"],
            outputs: ["mapped_ids"],
            attributes: [pb_attr_int("axis", 0)]
          ),
          # 3. Append EOS token (1) so step >= enc_len always emits EOS
          pb_node(
            op_type: "Concat",
            inputs: ["mapped_ids", "eos_const"],
            outputs: ["target_seq"],
            attributes: [pb_attr_int("axis", 0)]
          ),
          # 4. Build positions [0, 1, ..., dec_len - 1]
          pb_node(
            op_type: "Shape",
            inputs: ["input_ids"],
            outputs: ["dec_shape"]
          ),
          pb_node(
            op_type: "Gather",
            inputs: ["dec_shape", "idx_1"],
            outputs: ["dec_len"],
            attributes: [pb_attr_int("axis", 0)]
          ),
          pb_node(
            op_type: "Range",
            inputs: ["zero_scalar", "dec_len", "one_scalar"],
            outputs: ["positions"]
          ),
          # 5. Clamp positions to max_idx = enc_len
          pb_node(
            op_type: "Shape",
            inputs: ["enc_ids_1d"],
            outputs: ["enc_shape"]
          ),
          pb_node(
            op_type: "Gather",
            inputs: ["enc_shape", "idx_0"],
            outputs: ["max_idx"],
            attributes: [pb_attr_int("axis", 0)]
          ),
          pb_node(
            op_type: "Min",
            inputs: ["positions", "max_idx"],
            outputs: ["clamped_pos"]
          ),
          # 6. Gather predicted token IDs for each decoder position and convert to OneHot logits
          pb_node(
            op_type: "Gather",
            inputs: ["target_seq", "clamped_pos"],
            outputs: ["pred_ids"],
            attributes: [pb_attr_int("axis", 0)]
          ),
          pb_node(
            op_type: "OneHot",
            inputs: ["pred_ids", "vocab_depth", "onehot_values"],
            outputs: ["logits_2d"],
            attributes: [pb_attr_int("axis", -1)]
          ),
          pb_node(
            op_type: "Unsqueeze",
            inputs: ["logits_2d", "axis_0"],
            outputs: ["logits"]
          )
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

        outputs = [
          pb_value_info("logits", FLOAT, ["batch", "dec_len", vocab_size])
        ]

        graph = pb_graph(
          name: "ljack_demo_decoder",
          nodes: nodes,
          initializers: initializers,
          inputs: inputs,
          outputs: outputs
        )

        pb_model(graph: graph, ir_version: 7, opset_version: 13)
      end

      # --- Minimal Protobuf v3 Wire Format Helpers for ONNX ---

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
        # AttributeProto: name(1), i(3), type(20)
        pb_string_field(1, name) +
          pb_varint_field(3, val) +
          pb_varint_field(20, ATTR_INT)
      end

      def pb_node(op_type:, inputs:, outputs:, attributes: [])
        # NodeProto: input(1), output(2), op_type(4), attribute(5)
        buf = +"".b
        inputs.each { |i| buf << pb_string_field(1, i) }
        outputs.each { |o| buf << pb_string_field(2, o) }
        buf << pb_string_field(4, op_type)
        attributes.each { |a| buf << pb_bytes_field(5, a) }
        buf
      end

      def pb_tensor_int64(name, dims, values)
        # TensorProto: dims(1), data_type(2), name(8), raw_data(9)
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
        # TensorShapeProto.Dimension: dim_value(1) or dim_param(2)
        shape_buf = +"".b
        dims.each do |d|
          dim_msg = d.is_a?(Integer) ? pb_varint_field(1, d) : pb_string_field(2, d)
          shape_buf << pb_bytes_field(1, dim_msg)
        end

        # TypeProto.Tensor: elem_type(1), shape(2)
        tensor_type = pb_varint_field(1, elem_type) + pb_bytes_field(2, shape_buf)
        # TypeProto: tensor_type(1)
        type_proto = pb_bytes_field(1, tensor_type)
        # ValueInfoProto: name(1), type(2)
        pb_string_field(1, name) + pb_bytes_field(2, type_proto)
      end

      def pb_graph(name:, nodes:, initializers:, inputs:, outputs:)
        # GraphProto: node(1), name(2), initializer(5), input(11), output(12)
        buf = +"".b
        nodes.each { |n| buf << pb_bytes_field(1, n) }
        buf << pb_string_field(2, name)
        initializers.each { |t| buf << pb_bytes_field(5, t) }
        inputs.each { |i| buf << pb_bytes_field(11, i) }
        outputs.each { |o| buf << pb_bytes_field(12, o) }
        buf
      end

      def pb_model(graph:, ir_version: 7, opset_version: 13)
        # OperatorSetIdProto: domain(1), version(2)
        opset = pb_string_field(1, "") + pb_varint_field(2, opset_version)
        # ModelProto: ir_version(1), producer_name(2), graph(7), opset_import(8)
        pb_varint_field(1, ir_version) +
          pb_string_field(2, "ljack-demo-builder") +
          pb_bytes_field(7, graph) +
          pb_bytes_field(8, opset)
      end
    end
  end
end
