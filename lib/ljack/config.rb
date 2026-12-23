# frozen_string_literal: true

module Ljack
  class Config
    DEFAULT_LISTEN_URL = "http://127.0.0.1:8787"
    DEFAULT_UPSTREAM_URL = "https://api.anthropic.com"
    DEFAULT_MAX_TOKENS = 160
    DEFAULT_LLM_TIMEOUT = 15.0
    DEFAULT_REWRITE_BIAS = -0.4
    DEFAULT_LORA_REPO = "kyuuri1791/ljack"

    attr_accessor :listen_url,
                  :upstream_url,
                  :llm_url,
                  :llm_model,
                  :llm_timeout,
                  :max_tokens,
                  :rewrite_bias,
                  :system_prompt,
                  :llama_server_bin,
                  :llama_port,
                  :speculative_decoding,
                  :lora_path,
                  :lora_repo,
                  :sentence_delimiters,
                  :max_buffer_chars,
                  :context_sentences,
                  :rewrite_tools,
                  :log_rewrites,
                  :dump_corpus_path

    def initialize(
      listen_url: DEFAULT_LISTEN_URL,
      upstream_url: DEFAULT_UPSTREAM_URL,
      llm_url: nil,
      llm_model: nil,
      llm_timeout: DEFAULT_LLM_TIMEOUT,
      max_tokens: DEFAULT_MAX_TOKENS,
      rewrite_bias: DEFAULT_REWRITE_BIAS,
      system_prompt: nil,
      llama_server_bin: nil,
      llama_port: nil,
      speculative_decoding: true,
      lora_path: nil,
      lora_repo: DEFAULT_LORA_REPO,
      sentence_delimiters: /[。！？\n]/,
      max_buffer_chars: 400,
      context_sentences: 2,
      rewrite_tools: true,
      log_rewrites: false,
      dump_corpus_path: nil
    )
      @listen_url = listen_url
      @upstream_url = upstream_url
      @llm_url = llm_url
      @llm_model = llm_model
      @llm_timeout = llm_timeout
      @max_tokens = max_tokens
      @rewrite_bias = rewrite_bias.to_f
      @system_prompt = system_prompt
      @llama_server_bin = llama_server_bin
      @llama_port = llama_port
      @speculative_decoding = speculative_decoding
      @lora_path = lora_path
      @lora_repo = lora_repo
      @sentence_delimiters = sentence_delimiters
      @max_buffer_chars = max_buffer_chars
      @context_sentences = context_sentences
      @rewrite_tools = rewrite_tools
      @log_rewrites = log_rewrites
      @dump_corpus_path = dump_corpus_path
    end
  end
end
