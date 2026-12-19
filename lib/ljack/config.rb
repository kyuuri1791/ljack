# frozen_string_literal: true

module Ljack
  class Config
    DEFAULT_LISTEN_URL = "http://127.0.0.1:8787"
    DEFAULT_UPSTREAM_URL = "https://api.anthropic.com"

    attr_accessor :listen_url,
                  :upstream_url,
                  :model_dir,
                  :ractor_workers,
                  :enable_rules,
                  :enable_onnx,
                  :max_new_tokens,
                  :repetition_penalty,
                  :sentence_delimiters,
                  :max_buffer_chars,
                  :log_rewrites,
                  :onnx_intra_op_threads

    def initialize(
      listen_url: DEFAULT_LISTEN_URL,
      upstream_url: DEFAULT_UPSTREAM_URL,
      model_dir: nil,
      ractor_workers: 2,
      enable_rules: true,
      enable_onnx: false,
      max_new_tokens: 128,
      repetition_penalty: 1.0,
      sentence_delimiters: /[。！？\n]/,
      max_buffer_chars: 400,
      log_rewrites: false,
      onnx_intra_op_threads: nil
    )
      @listen_url = listen_url
      @upstream_url = upstream_url
      @model_dir = model_dir
      @ractor_workers = ractor_workers
      @enable_rules = enable_rules
      @enable_onnx = enable_onnx || !model_dir.nil?
      @max_new_tokens = max_new_tokens
      @repetition_penalty = repetition_penalty
      @sentence_delimiters = sentence_delimiters
      @max_buffer_chars = max_buffer_chars
      @log_rewrites = log_rewrites
      @onnx_intra_op_threads = onnx_intra_op_threads
    end
  end
end
