# frozen_string_literal: true

require "json"
require "tokenizers"

module Ljack
  module Onnx
    # Unified tokenizer wrapper supporting:
    # 1. Hugging Face `tokenizer.json` via the `tokenizers` gem (for real T5/BART ONNX exports).
    # 2. Pure Ruby `simple_vocab.json` longest-match tokenizer (for lightweight demo/testing).
    class Tokenizer
      attr_reader :pad_token_id, :eos_token_id, :decoder_start_token_id, :unk_token_id, :prefix, :backend_type

      def self.load(model_dir)
        config = load_json(File.join(model_dir, "config.json")) || {}
        gen_config = load_json(File.join(model_dir, "generation_config.json")) || {}

        tokenizer_json = File.join(model_dir, "tokenizer.json")
        simple_vocab = File.join(model_dir, "simple_vocab.json")

        if File.exist?(tokenizer_json)
          hf_tokenizer = ::Tokenizers.from_file(tokenizer_json)
          new(backend: hf_tokenizer, backend_type: :hf_tokenizers, config: config, gen_config: gen_config)
        elsif File.exist?(simple_vocab)
          vocab_data = load_json(simple_vocab)
          new(backend: SimpleVocabBackend.new(vocab_data), backend_type: :simple_vocab, config: config, gen_config: gen_config)
        else
          raise ArgumentError, "No tokenizer.json or simple_vocab.json found in #{model_dir}"
        end
      end

      def self.load_json(path)
        return nil unless File.exist?(path)

        JSON.parse(File.read(path, encoding: "UTF-8"))
      end

      def initialize(backend:, backend_type:, config: {}, gen_config: {})
        @backend = backend
        @backend_type = backend_type
        @pad_token_id = gen_config["pad_token_id"] || config["pad_token_id"] || 0
        @eos_token_id = gen_config["eos_token_id"] || config["eos_token_id"] || 1
        @eos_token_id = @eos_token_id.first if @eos_token_id.is_a?(Array)
        @decoder_start_token_id = gen_config["decoder_start_token_id"] || config["decoder_start_token_id"] || @pad_token_id
        @unk_token_id = config["unk_token_id"] || 2
        @prefix = config["ljack_prefix"].to_s
      end

      def encode(text)
        input = @prefix.empty? ? text : "#{@prefix}#{text}"
        case @backend_type
        when :hf_tokenizers
          encoding = @backend.encode(input)
          ids = encoding.ids
          mask = encoding.attention_mask
          mask = Array.new(ids.length, 1) if mask.nil? || mask.empty?
          [ids, mask]
        when :simple_vocab
          @backend.encode(input)
        end
      end

      def decode(ids, skip_special_tokens: true)
        case @backend_type
        when :hf_tokenizers
          @backend.decode(ids, skip_special_tokens: skip_special_tokens)
        when :simple_vocab
          @backend.decode(ids, skip_special_tokens: skip_special_tokens)
        end
      end

      # Minimal Pure Ruby longest-match tokenizer for self-contained ONNX demo models.
      # Tracks out-of-vocabulary characters so unknown kanji are preserved verbatim on decode.
      class SimpleVocabBackend
        def initialize(vocab_data)
          @token_to_id = vocab_data.fetch("token_to_id")
          @id_to_token = @token_to_id.invert
          @special_ids = (vocab_data["special_ids"] || [0, 1, 2]).each_with_object({}) { |id, h| h[id] = true }
          @unk_id = vocab_data["unk_token_id"] || 2
          @eos_id = vocab_data["eos_token_id"] || 1
          @last_unk_chars = []
          # Pre-sort non-special multi-char tokens longest first for greedy matching
          @sorted_tokens = @token_to_id.keys
            .reject { |t| @special_ids[@token_to_id[t]] || t.empty? }
            .sort_by { |t| -t.length }
        end

        def encode(text)
          ids = []
          @last_unk_chars = []
          pos = 0
          len = text.length

          while pos < len
            matched_token = @sorted_tokens.find { |tok| text[pos, tok.length] == tok }
            if matched_token
              ids << @token_to_id[matched_token]
              pos += matched_token.length
            else
              @last_unk_chars << text[pos]
              ids << @unk_id
              pos += 1
            end
          end

          ids << @eos_id
          [ids, Array.new(ids.length, 1)]
        end

        def decode(ids, skip_special_tokens: true)
          out = +""
          unk_idx = 0
          ids.each do |id|
            if id == @unk_id
              if unk_idx < @last_unk_chars.length
                out << @last_unk_chars[unk_idx]
                unk_idx += 1
              end
              next
            end
            next if skip_special_tokens && @special_ids[id]

            tok = @id_to_token[id]
            out << tok if tok
          end
          out
        end
      end
    end
  end
end
