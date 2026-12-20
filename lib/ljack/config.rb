# frozen_string_literal: true

module Ljack
  class Config
    DEFAULT_LISTEN_URL = "http://127.0.0.1:8787"
    DEFAULT_UPSTREAM_URL = "https://api.anthropic.com"
    DEFAULT_LLM_MODEL = "auto"
    DEFAULT_MAX_TOKENS = 160
    DEFAULT_LLM_TIMEOUT = 15.0

    attr_accessor :listen_url,
                  :upstream_url,
                  :llm_url,
                  :llm_model,
                  :llm_timeout,
                  :max_tokens,
                  :system_prompt,
                  :no_think,
                  :llama_server_bin,
                  :llama_port,
                  :speculative_decoding,
                  :sentence_delimiters,
                  :max_buffer_chars,
                  :log_rewrites

    def initialize(
      listen_url: DEFAULT_LISTEN_URL,
      upstream_url: DEFAULT_UPSTREAM_URL,
      llm_url: nil,
      llm_model: DEFAULT_LLM_MODEL,
      llm_timeout: DEFAULT_LLM_TIMEOUT,
      max_tokens: DEFAULT_MAX_TOKENS,
      system_prompt: nil,
      no_think: nil,
      llama_server_bin: nil,
      llama_port: nil,
      speculative_decoding: true,
      sentence_delimiters: /[。！？\n]/,
      max_buffer_chars: 400,
      log_rewrites: false
    )
      @listen_url = listen_url
      @upstream_url = upstream_url
      @llm_url = llm_url
      @llm_model = llm_model
      @llm_timeout = llm_timeout
      @max_tokens = max_tokens
      @system_prompt = system_prompt
      @no_think = no_think
      @llama_server_bin = llama_server_bin
      @llama_port = llama_port
      @speculative_decoding = speculative_decoding
      @sentence_delimiters = sentence_delimiters
      @max_buffer_chars = max_buffer_chars
      @log_rewrites = log_rewrites
    end
  end
end
