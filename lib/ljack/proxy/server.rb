# frozen_string_literal: true

require "async"
require "async/http/server"
require "async/http/client"
require "async/http/endpoint"
require "protocol/http/headers"
require "protocol/http/body/writable"
require "protocol/http/body/buffered"

require_relative "../sse/stream_rewriter"
require_relative "../tools/policy"
require_relative "message_rewriter"

module Ljack
  module Proxy
    # Non-blocking Async::HTTP reverse proxy for Anthropic Messages SSE and JSON responses.
    #
    # Point Claude Code at it via:
    #   ANTHROPIC_BASE_URL=http://127.0.0.1:8787 claude
    class Server
      HOP_BY_HOP_HEADERS = %w[
        connection
        keep-alive
        proxy-authenticate
        proxy-authorization
        te
        trailer
        transfer-encoding
        upgrade
        host
      ].freeze

      attr_reader :config, :pipeline

      def initialize(config:, pipeline:)
        @config = config
        @pipeline = pipeline
        @listen_endpoint = Async::HTTP::Endpoint.parse(config.listen_url)
        @upstream_endpoint = Async::HTTP::Endpoint.parse(config.upstream_url)
      end

      # Starts the Async::HTTP server. Must be called inside or outside an Async block.
      # Yields the Async::Task once started if a block is given.
      def run(&on_ready)
        Async do |task|
          client = Async::HTTP::Client.new(@upstream_endpoint)
          server = Async::HTTP::Server.for(@listen_endpoint) do |request|
            handle_request(request, client)
          end

          server_task = task.async { server.run }
          on_ready&.call(server_task, client)
          server_task.wait
        ensure
          client&.close
        end
      end

      def handle_request(request, client)
        upstream_headers = build_upstream_headers(request.headers)
        request_body_bytes = request.body ? request.body.join : nil
        upstream_body = request_body_bytes ? Protocol::HTTP::Body::Buffered.wrap(request_body_bytes) : nil
        is_messages_api = messages_endpoint?(request.path)

        tool_policy = if is_messages_api
                        Ljack::Tools::Policy.from_request_body(request_body_bytes, enabled: @config.rewrite_tools)
                      else
                        Ljack::Tools::Policy.new(enabled: false)
                      end

        upstream_request = Protocol::HTTP::Request.new(
          @upstream_endpoint.scheme,
          @upstream_endpoint.authority,
          request.method,
          request.path,
          nil,
          upstream_headers,
          upstream_body
        )

        upstream_response = client.call(upstream_request)
        content_type = Array(upstream_response.headers["content-type"]).join(", ")

        if sse_response?(content_type)
          stream_sse_response(upstream_response, tool_policy: tool_policy)
        elsif is_messages_api && upstream_response.status == 200 && json_response?(content_type)
          rewrite_json_message_response(upstream_response, tool_policy: tool_policy)
        else
          passthrough_response(upstream_response)
        end
      rescue => e
        $stderr.puts("[ljack proxy error] #{e.class}: #{e.message}")
        Protocol::HTTP::Response[
          502,
          { "content-type" => "application/json" },
          [JSON.generate("type" => "error", "error" => { "type" => "proxy_error", "message" => e.message })]
        ]
      end

      private

      def messages_endpoint?(path)
        return false unless path.is_a?(String)

        clean_path = path.split("?", 2).first
        clean_path == "/v1/messages"
      end

      def sse_response?(content_type)
        content_type.downcase.include?("text/event-stream")
      end

      def json_response?(content_type)
        content_type.downcase.include?("application/json")
      end

      def stream_sse_response(upstream_response, tool_policy:)
        downstream_headers = filter_response_headers(upstream_response.headers, strip_length: true)
        downstream_headers["cache-control"] ||= "no-cache"
        downstream_body = Protocol::HTTP::Body::Writable.new

        rewriter = Ljack::Sse::StreamRewriter.new(
          transformer: ->(segment, context: nil) { @pipeline.transform(segment, context: context) },
          delimiters: @config.sentence_delimiters,
          max_buffer_chars: @config.max_buffer_chars,
          context_sentences: @config.context_sentences,
          tool_policy: tool_policy
        )

        Async::Task.current.async do
          stream_error = nil
          begin
            upstream_response.body&.each do |chunk|
              rewritten = rewriter.feed(chunk)
              downstream_body.write(rewritten) unless rewritten.empty?
            end
            tail = rewriter.finish
            downstream_body.write(tail) unless tail.empty?
          rescue => e
            stream_error = e
            $stderr.puts("[ljack stream error] #{e.class}: #{e.message}")
          ensure
            upstream_response.body&.close
            downstream_body.close_write(stream_error)
          end
        end

        Protocol::HTTP::Response[upstream_response.status, downstream_headers, downstream_body]
      end

      def rewrite_json_message_response(upstream_response, tool_policy:)
        body_bytes = upstream_response.body ? upstream_response.body.join : nil
        upstream_response.body&.close

        rewriter = MessageRewriter.new(
          transformer: ->(segment, context: nil) { @pipeline.transform(segment, context: context) },
          delimiters: @config.sentence_delimiters,
          max_buffer_chars: @config.max_buffer_chars,
          context_sentences: @config.context_sentences,
          tool_policy: tool_policy
        )
        rewritten_bytes = rewriter.rewrite_body(body_bytes)
        downstream_headers = filter_response_headers(upstream_response.headers, strip_length: true)
        downstream_body = rewritten_bytes ? Protocol::HTTP::Body::Buffered.wrap(rewritten_bytes) : nil

        Protocol::HTTP::Response[upstream_response.status, downstream_headers, downstream_body]
      end

      def passthrough_response(upstream_response)
        downstream_headers = filter_response_headers(upstream_response.headers, strip_length: false)
        body_bytes = upstream_response.body ? upstream_response.body.join : nil
        upstream_response.body&.close
        downstream_body = body_bytes ? Protocol::HTTP::Body::Buffered.wrap(body_bytes) : nil

        Protocol::HTTP::Response[upstream_response.status, downstream_headers, downstream_body]
      end

      def build_upstream_headers(headers)
        out = Protocol::HTTP::Headers.new
        headers.each do |key, value|
          lk = key.downcase
          next if HOP_BY_HOP_HEADERS.include?(lk)
          next if lk == "accept-encoding"
          next if lk == "content-length"

          out.add(key, value)
        end
        # Request uncompressed stream so we can parse & rewrite SSE/JSON cleanly
        out["accept-encoding"] = "identity"
        out
      end

      def filter_response_headers(headers, strip_length:)
        out = Protocol::HTTP::Headers.new
        headers.each do |key, value|
          lk = key.downcase
          next if HOP_BY_HOP_HEADERS.include?(lk)
          next if strip_length && (lk == "content-length" || lk == "content-encoding")

          out.add(key, value)
        end
        out
      end
    end
  end
end
