# frozen_string_literal: true

require_relative "test_helper"
require "async"
require "async/http/server"
require "async/http/endpoint"
require "json"
require "socket"

class LlmClientTest < Minitest::Test
  def allocate_port
    s = TCPServer.new("127.0.0.1", 0)
    port = s.addr[1]
    s.close
    port
  end

  def test_normalizes_endpoint_url_and_system_prompt
    c1 = Ljack::Llm::Client.new(Ljack::Config.new(llm_url: "http://127.0.0.1:8080"))
    assert_equal "http://127.0.0.1:8080/v1/chat/completions", c1.endpoint_url
    assert_equal Ljack::Llm::Prompt::DEFAULT_SYSTEM_PROMPT, c1.system_prompt

    c2 = Ljack::Llm::Client.new(Ljack::Config.new(llm_url: "http://127.0.0.1:8080/v1/", system_prompt: "カスタム"))
    assert_equal "http://127.0.0.1:8080/v1/chat/completions", c2.endpoint_url
    assert_equal "カスタム", c2.system_prompt
  end

  def test_async_and_sync_requests_with_think_strip
    port = allocate_port
    llm_url = "http://127.0.0.1:#{port}/v1"
    received_payloads = []

    Async do |task|
      ep = Async::HTTP::Endpoint.parse("http://127.0.0.1:#{port}")
      server = Async::HTTP::Server.for(ep) do |req|
        body = JSON.parse(req.body.join)
        received_payloads << body

        user_text = body["messages"].last["content"]
        rewritten = "<think>reasoning</think>\n#{user_text.sub('することができます', 'できます')}"

        Protocol::HTTP::Response[
          200,
          { "content-type" => "application/json" },
          [JSON.generate("choices" => [{ "message" => { "content" => rewritten } }])]
        ]
      end

      server_task = task.async { server.run }
      sleep(0.05)

      client = Ljack::Llm::Client.new(Ljack::Config.new(llm_url: llm_url))

      begin
        out1 = client.generate("設定を変更することができます。")
        assert_equal "設定を変更できます。", out1

        out2 = nil
        Thread.new do
          sync_client = Ljack::Llm::Client.new(Ljack::Config.new(llm_url: llm_url))
          out2 = sync_client.generate("同期でも変更することができます。")
          sync_client.shutdown
        end.join
        assert_equal "同期でも変更できます。", out2
      ensure
        client.shutdown
        server_task.stop
      end
    end

    assert_equal 2, received_payloads.length
    assert received_payloads[0]["cache_prompt"]
    assert received_payloads[1]["cache_prompt"]
    assert_equal({ "143617" => 0.4 }, received_payloads[0]["logit_bias"])
    assert_equal "<target>\n設定を変更することができます。\n</target>", received_payloads[0]["messages"].last["content"]
  end

  def test_keep_marker_rewrite_prefix_and_logit_bias
    port = allocate_port
    llm_url = "http://127.0.0.1:#{port}/v1"
    received_payloads = []

    Async do |task|
      ep = Async::HTTP::Endpoint.parse("http://127.0.0.1:#{port}")
      server = Async::HTTP::Server.for(llm_ep = ep) do |req|
        body = JSON.parse(req.body.join)
        received_payloads << body
        user_msg = body["messages"].last["content"]
        reply = if user_msg.include?("すでに自然") || user_msg.include?("✓")
                  "✓"
                else
                  "→この引数で上限を指定します。"
                end

        Protocol::HTTP::Response[
          200,
          { "content-type" => "application/json" },
          [JSON.generate("choices" => [{ "message" => { "content" => reply } }])]
        ]
      end

      server_task = task.async { llm_ep && server.run }
      sleep(0.05)

      client = Ljack::Llm::Client.new(Ljack::Config.new(llm_url: llm_url, rewrite_bias: 1.25))
      begin
        kept = client.generate("これはすでに自然な技術日本語です。")
        assert_equal "これはすでに自然な技術日本語です。", kept

        rewritten = client.generate("この引数は上限を指定するために使用されます。")
        assert_equal "この引数で上限を指定します。", rewritten

        with_check = client.generate("チェック項目 ✓ は完了しています。")
        assert_equal "チェック項目 ✓ は完了しています。", with_check
      ensure
        client.shutdown
        server_task.stop
      end
    end

    assert_equal({ "143617" => -1.25 }, received_payloads[0]["logit_bias"])
    assert_equal({ "143617" => -1.25 }, received_payloads[1]["logit_bias"])
    assert_nil received_payloads[2]["logit_bias"], "Must omit logit_bias when source text itself contains ✓"
  end

  def test_returns_nil_on_connection_error_so_pipeline_falls_back
    port = allocate_port
    config = Ljack::Config.new(llm_url: "http://127.0.0.1:#{port}/v1", llm_timeout: 1.0)
    pipeline = Ljack::Pipeline.new(config)

    input = "文字の大きさを32pxに設定することができます。"
    assert_equal input, pipeline.transform(input)
  ensure
    pipeline&.shutdown
  end
end
