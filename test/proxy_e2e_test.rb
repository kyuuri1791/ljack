# frozen_string_literal: true

require_relative "test_helper"
require "async"
require "async/http/server"
require "async/http/client"
require "async/http/endpoint"
require "protocol/http/body/writable"

class ProxyE2eTest < Minitest::Test
  def sse_event(name, payload)
    "event: #{name}\ndata: #{JSON.generate(payload)}\n\n"
  end

  def test_end_to_end_sse_proxy_with_ractor_and_real_onnx_model
    Dir.mktmpdir do |model_dir|
      Ljack::Onnx::DemoModelBuilder.build(model_dir)

      upstream_url = "http://127.0.0.1:18981"
      proxy_url = "http://127.0.0.1:18982"

      # Disable rule naturalizer so we prove the ONNX Seq2Seq loop itself rewrites the stream!
      config = Ljack::Config.new(
        listen_url: proxy_url,
        upstream_url: upstream_url,
        model_dir: model_dir,
        ractor_workers: 2,
        enable_rules: false,
        enable_onnx: true,
        max_new_tokens: 64,
        repetition_penalty: 1.0
      )

      pipeline = Ljack::Pipeline.new(config)
      received_headers = {}
      sse_body_received = nil
      json_body_received = nil

      begin
        Async do |task|
          # 1. Start Mock Anthropic Upstream Server
          upstream_ep = Async::HTTP::Endpoint.parse(upstream_url)
          upstream_server = Async::HTTP::Server.for(upstream_ep) do |req|
            received_headers["x-api-key"] = req.headers["x-api-key"]
            received_headers["anthropic-version"] = req.headers["anthropic-version"]

            if req.path == "/v1/messages"
              body = Protocol::HTTP::Body::Writable.new
              task.async do
                events = [
                  sse_event("message_start", { "type" => "message_start", "message" => { "id" => "msg_1" } }),
                  sse_event("content_block_start", { "type" => "content_block_start", "index" => 0, "content_block" => { "type" => "text", "text" => "" } }),
                  sse_event("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "text_delta", "text" => "重要な点として、" } }),
                  sse_event("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "text_delta", "text" => "この機能を使用することが" } }),
                  sse_event("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "text_delta", "text" => "できます。\n```rb\n# を使用することができます\n```\n" } }),
                  sse_event("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "text_delta", "text" => "設定を行う必要があります。" } }),
                  sse_event("content_block_stop", { "type" => "content_block_stop", "index" => 0 }),
                  sse_event("message_stop", { "type" => "message_stop" })
                ]
                events.each do |ev|
                  body.write(ev)
                  sleep(0.005)
                end
                body.close_write
              end

              Protocol::HTTP::Response[
                200,
                { "content-type" => "text/event-stream; charset=utf-8" },
                body
              ]
            else
              Protocol::HTTP::Response[
                200,
                { "content-type" => "application/json" },
                [JSON.generate("models" => ["claude-sonnet-4"])]
              ]
            end
          end

          upstream_task = task.async { upstream_server.run }

          # 2. Start Ljack Proxy Server
          proxy_ep = Async::HTTP::Endpoint.parse(proxy_url)
          proxy_client = Async::HTTP::Client.new(upstream_ep)
          proxy = Ljack::Proxy::Server.new(config: config, pipeline: pipeline)
          proxy_server = Async::HTTP::Server.for(proxy_ep) do |req|
            proxy.handle_request(req, proxy_client)
          end
          proxy_task = task.async { proxy_server.run }

          sleep(0.05)

          # 3. Call Proxy like Claude Code would
          client = Async::HTTP::Client.new(proxy_ep)

          # 3a. Streaming SSE request
          headers = {
            "x-api-key" => "sk-ant-test-key",
            "anthropic-version" => "2023-06-01",
            "content-type" => "application/json"
          }
          resp = client.post("/v1/messages", headers, JSON.generate("stream" => true))
          assert_equal 200, resp.status
          assert_includes Array(resp.headers["content-type"]).join(", "), "text/event-stream"
          sse_body_received = resp.read

          # 3b. Non-SSE JSON passthrough request
          json_resp = client.get("/v1/models", headers)
          assert_equal 200, json_resp.status
          json_body_received = JSON.parse(json_resp.read)

          client.close
          proxy_client.close
          proxy_task.stop
          upstream_task.stop
        end
      ensure
        pipeline.shutdown
      end

      assert_equal ["sk-ant-test-key"], Array(received_headers["x-api-key"])
      assert_equal ["2023-06-01"], Array(received_headers["anthropic-version"])
      assert_equal({ "models" => ["claude-sonnet-4"] }, json_body_received)

      # Parse SSE stream received by client
      parser = Ljack::Sse::Parser.new
      events = parser.feed(sse_body_received) + parser.flush
      text = events.filter_map do |ev|
        next unless ev.event == "content_block_delta"

        data = JSON.parse(ev.data)
        data.dig("delta", "text") if data.dig("delta", "type") == "text_delta"
      end.join

      assert_includes text, "この機能を使えます。\n"
      assert_includes text, "# を使用することができます"
      assert_includes text, "設定が必要です。"
      assert_includes events.map(&:event), "message_stop", "Expected message_stop SSE event to arrive cleanly before EOF"
    end
  end
end
