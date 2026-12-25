# frozen_string_literal: true

module Ljack
  class Config
    DEFAULT_LISTEN_URL = "http://127.0.0.1:8787"
    DEFAULT_UPSTREAM_URL = "https://api.anthropic.com"
    DEFAULT_MAX_TOKENS = 160
    DEFAULT_LLM_TIMEOUT = 15.0
    DEFAULT_LORA_REPO = "kyuuri1791/ljack"

    attr_accessor :listen_url,
                  :upstream_url,
                  :llm_url,
                  :llm_timeout,
                  :max_tokens,
                  :llama_server_bin,
                  :llama_port,
                  :speculative_decoding,
                  :lora_repo,
                  :sentence_delimiters,
                  :max_buffer_chars,
                  :rewrite_tools,
                  :log_rewrites,
                  :dump_corpus_path

    def initialize(
      listen_url: DEFAULT_LISTEN_URL,
      upstream_url: DEFAULT_UPSTREAM_URL,
      llm_url: nil,
      llm_timeout: DEFAULT_LLM_TIMEOUT,
      max_tokens: DEFAULT_MAX_TOKENS,
      llama_server_bin: nil,
      llama_port: nil,
      speculative_decoding: true,
      lora_repo: DEFAULT_LORA_REPO,
      sentence_delimiters: /[。！？\n]/,
      max_buffer_chars: 400,
      rewrite_tools: true,
      log_rewrites: false,
      dump_corpus_path: nil
    )
      @listen_url = listen_url
      @upstream_url = upstream_url
      @llm_url = llm_url
      @llm_timeout = llm_timeout
      @max_tokens = max_tokens
      @llama_server_bin = llama_server_bin
      @llama_port = llama_port
      @speculative_decoding = speculative_decoding
      @lora_repo = lora_repo
      @sentence_delimiters = sentence_delimiters
      @max_buffer_chars = max_buffer_chars
      @rewrite_tools = rewrite_tools
      @log_rewrites = log_rewrites
      @dump_corpus_path = dump_corpus_path
    end
  end
end
