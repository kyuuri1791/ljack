# frozen_string_literal: true

require_relative "test_helper"
require "async"
require "async/http/server"
require "async/http/client"
require "async/http/endpoint"
require "protocol/http/body/writable"
require "socket"

class ProxyE2eTest < Minitest::Test
  def sse_event(name, payload)
    "event: #{name}\ndata: #{JSON.generate(payload)}\n\n"
  end

  def allocate_port
    s = TCPServer.new("127.0.0.1", 0)
    port = s.addr[1]
    s.close
    port
  end

  def test_end_to_end_sse_proxy_with_local_llm_server
    llm_port = allocate_port
    upstream_port = allocate_port
    proxy_port = allocate_port

    llm_url = "http://127.0.0.1:#{llm_port}/v1"
    upstream_url = "http://127.0.0.1:#{upstream_port}"
    proxy_url = "http://127.0.0.1:#{proxy_port}"

    config = Ljack::Config.new(
      listen_url: proxy_url,
      upstream_url: upstream_url,
      llm_url: llm_url,
      llm_model: "8b"
    )

    pipeline = Ljack::Pipeline.new(config)
    received_headers = {}
    llm_calls = []
    sse_body_received = nil
    json_body_received = nil

    begin
      Async do |task|
        # 1. Start Mock Local OpenAI-compatible LLM Server
        llm_ep = Async::HTTP::Endpoint.parse("http://127.0.0.1:#{llm_port}")
        llm_server = Async::HTTP::Server.for(llm_ep) do |req|
          payload = JSON.parse(req.body.join)
          user_text = payload["messages"].last["content"].sub(/\A\/no_think\n/, "")
          llm_calls << user_text

          target_text = if user_text =~ /<target>\n(.*?)\n<\/target>/m
                          Regexp.last_match(1)
                        else
                          user_text
                        end

          rewritten = target_text
            .sub("重要な点として、", "")
            .sub("を使用することができます", "を使えます")
            .sub("を行う必要があります", "が必要です")
            .sub("Rails 8.1 には Ruby 3.2.0 以上が必要です(8.0 と同じ)。", "Rails 8.1 を動かすには、(8.0 と同じく) Ruby 3.2.0 以上が必要です。")

          Protocol::HTTP::Response[
            200,
            { "content-type" => "application/json" },
            [JSON.generate("choices" => [{ "message" => { "content" => rewritten } }])]
          ]
        end
        llm_task = task.async { llm_server.run }

        # 2. Start Mock Anthropic Upstream Server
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
                sse_event("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "text_delta", "text" => "Rails 8.1 には Ruby 3.2.0 以上が必要です(8.0 と同じ)。\n" } }),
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

        # 3. Start Ljack Proxy Server
        proxy_ep = Async::HTTP::Endpoint.parse(proxy_url)
        proxy_client = Async::HTTP::Client.new(upstream_ep)
        proxy = Ljack::Proxy::Server.new(config: config, pipeline: pipeline)
        proxy_server = Async::HTTP::Server.for(proxy_ep) do |req|
          proxy.handle_request(req, proxy_client)
        end
        proxy_task = task.async { proxy_server.run }

        sleep(0.05)

        # 4. Call Proxy like Claude Code would
        client = Async::HTTP::Client.new(proxy_ep)
        headers = {
          "x-api-key" => "sk-ant-test-key",
          "anthropic-version" => "2023-06-01",
          "content-type" => "application/json"
        }

        resp = client.post("/v1/messages", headers, JSON.generate("stream" => true))
        assert_equal 200, resp.status
        assert_includes Array(resp.headers["content-type"]).join(", "), "text/event-stream"
        sse_body_received = resp.read

        json_resp = client.get("/v1/models", headers)
        assert_equal 200, json_resp.status
        json_body_received = JSON.parse(json_resp.read)

        client.close
        proxy_client.close
        proxy_task.stop
        upstream_task.stop
        llm_task.stop
      end
    ensure
      pipeline.shutdown
    end

    assert_equal ["sk-ant-test-key"], Array(received_headers["x-api-key"])
    assert_equal ["2023-06-01"], Array(received_headers["anthropic-version"])
    assert_equal({ "models" => ["claude-sonnet-4"] }, json_body_received)

    parser = Ljack::Sse::Parser.new
    events = parser.feed(sse_body_received) + parser.flush
    text = events.filter_map do |ev|
      next unless ev.event == "content_block_delta"

      data = JSON.parse(ev.data)
      data.dig("delta", "text") if data.dig("delta", "type") == "text_delta"
    end.join

    assert_includes text, "この機能を使えます。\n"
    assert_includes text, "# を使用することができます"
    assert_includes text, "Rails 8.1 を動かすには、(8.0 と同じく) Ruby 3.2.0 以上が必要です。\n"
    assert_includes text, "設定が必要です。"
    assert_includes events.map(&:event), "message_stop"
    assert_equal 3, llm_calls.length
  end
end
