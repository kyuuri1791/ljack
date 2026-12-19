# frozen_string_literal: true

require_relative "ljack/version"
require_relative "ljack/config"
require_relative "ljack/model_store"
require_relative "ljack/text/masker"
require_relative "ljack/text/rule_naturalizer"
require_relative "ljack/sse/parser"
require_relative "ljack/sse/stream_rewriter"
require_relative "ljack/onnx/logit_selector"
require_relative "ljack/onnx/demo_model_builder"
require_relative "ljack/ractor_pool"
require_relative "ljack/pipeline"
require_relative "ljack/proxy/server"
require_relative "ljack/cli"

module Ljack
  class Error < StandardError; end

  module Onnx
    # Lazy-load ONNX Runtime & Tokenizers so `--no-onnx` mode starts cleanly without loading native libs.
    autoload :Tokenizer, File.expand_path("ljack/onnx/tokenizer", __dir__)
    autoload :Seq2Seq, File.expand_path("ljack/onnx/seq2seq", __dir__)
    autoload :InferenceWorker, File.expand_path("ljack/onnx/inference_worker", __dir__)
  end
end
