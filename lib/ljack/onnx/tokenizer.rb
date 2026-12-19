# frozen_string_literal: true

require "json"
require "tokenizers"

module Ljack
  module Onnx
    # Loads Hugging Face `tokenizer.json` via the `tokenizers` gem along with special token IDs
    # from `config.json` / `generation_config.json`.
    class Tokenizer
      attr_reader :pad_token_id, :eos_token_id, :decoder_start_token_id, :unk_token_id, :prefix

      def self.load(model_dir)
        config = load_json(File.join(model_dir, "config.json")) || {}
        gen_config = load_json(File.join(model_dir, "generation_config.json")) || {}

        tokenizer_json = File.join(model_dir, "tokenizer.json")
        unless File.exist?(tokenizer_json)
          raise ArgumentError, "tokenizer.json not found in #{model_dir}"
        end

        new(backend: ::Tokenizers.from_file(tokenizer_json), config: config, gen_config: gen_config)
      end

      def self.load_json(path)
        return nil unless File.exist?(path)

        JSON.parse(File.read(path, encoding: "UTF-8"))
      end

      def initialize(backend:, config: {}, gen_config: {})
        @backend = backend
        @pad_token_id = gen_config["pad_token_id"] || config["pad_token_id"] || 0
        @eos_token_id = gen_config["eos_token_id"] || config["eos_token_id"] || 1
        @eos_token_id = @eos_token_id.first if @eos_token_id.is_a?(Array)
        @decoder_start_token_id = gen_config["decoder_start_token_id"] || config["decoder_start_token_id"] || @pad_token_id
        @unk_token_id = config["unk_token_id"] || 2
        @prefix = config["ljack_prefix"].to_s
      end

      def encode(text)
        input = @prefix.empty? ? text : "#{@prefix}#{text}"
        encoding = @backend.encode(input)
        ids = encoding.ids
        mask = encoding.attention_mask
        mask = Array.new(ids.length, 1) if mask.nil? || mask.empty?
        [ids, mask]
      end

      def decode(ids, skip_special_tokens: true)
        @backend.decode(ids, skip_special_tokens: skip_special_tokens)
      end
    end
  end
end
