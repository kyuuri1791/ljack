# frozen_string_literal: true

require_relative "ljack/version"
require_relative "ljack/config"
require_relative "ljack/text/masker"
require_relative "ljack/markdown/framing"
require_relative "ljack/markdown/stream_rewriter"
require_relative "ljack/guards/integrity"
require_relative "ljack/tools/policy"
require_relative "ljack/tools/json_stream_rewriter"
require_relative "ljack/tools/bash_rewriter"
require_relative "ljack/tools/buffered_rewriter"
require_relative "ljack/sse/parser"
require_relative "ljack/sse/stream_rewriter"
require_relative "ljack/llm/prompt"
require_relative "ljack/llm/client"
require_relative "ljack/llm/server_manager"
require_relative "ljack/pipeline"
require_relative "ljack/proxy/message_rewriter"
require_relative "ljack/proxy/server"
require_relative "ljack/cli"

module Ljack
  class Error < StandardError; end
end
