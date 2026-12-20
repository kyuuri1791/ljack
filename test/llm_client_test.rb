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

  def test_normalizes_endpoint_url_and_no_think_inference
    c1 = Ljack::Llm::Client.new(Ljack::Config.new(llm_url: "http://127.0.0.1:8080", llm_model: "8b"))
    assert_equal "http://127.0.0.1:8080/v1/chat/completions", c1.endpoint_url
    assert c1.no_think

    c2 = Ljack::Llm::Client.new(Ljack::Config.new(llm_url: "http://127.0.0.1:8080/v1/", llm_model: "4b"))
    assert_equal "http://127.0.0.1:8080/v1/chat/completions", c2.endpoint_url
    refute c2.no_think

    c3 = Ljack::Llm::Client.new(Ljack::Config.new(llm_url: "http://127.0.0.1:8080/v1/chat/completions", llm_model: "qwen3:8b", no_think: false))
    assert_equal "http://127.0.0.1:8080/v1/chat/completions", c3.endpoint_url
    refute c3.no_think
  end

  def test_async_and_sync_requests_with_think_strip_and_400_retry
    port = allocate_port
    llm_url = "http://127.0.0.1:#{port}/v1"
    received_payloads = []

    Async do |task|
      ep = Async::HTTP::Endpoint.parse("http://127.0.0.1:#{port}")
      server = Async::HTTP::Server.for(ep) do |req|
        body = JSON.parse(req.body.join)
        received_payloads << body

        if body.key?("chat_template_kwargs")
          next Protocol::HTTP::Response[
            400,
            { "content-type" => "application/json" },
            [JSON.generate("error" => "unknown field chat_template_kwargs")]
          ]
        end

        user_text = body["messages"].last["content"].sub(/\A\/no_think\n/, "")
        rewritten = "<think>reasoning</think>\n#{user_text.sub('することができます', 'できます')}"

        Protocol::HTTP::Response[
          200,
          { "content-type" => "application/json" },
          [JSON.generate("choices" => [{ "message" => { "content" => rewritten } }])]
        ]
      end

      server_task = task.async { server.run }
      sleep(0.05)

      client = Ljack::Llm::Client.new(
        Ljack::Config.new(llm_url: llm_url, llm_model: "8b", no_think: true)
      )

      begin
        # 1st call: Async context, triggers 400 on chat_template_kwargs and retries cleanly
        out1 = client.generate("設定を変更することができます。")
        assert_equal "設定を変更できます。", out1

        # 2nd call: Async context, no longer sends chat_template_kwargs
        out2 = client.generate("文字を変更することができます。")
        assert_equal "文字を変更できます。", out2

        # 3rd call: Sync Net::HTTP path from a separate Thread outside Async::Task
        out3 = nil
        Thread.new do
          sync_client = Ljack::Llm::Client.new(
            Ljack::Config.new(llm_url: llm_url, llm_model: "4b", no_think: false)
          )
          out3 = sync_client.generate("同期でも変更することができます。")
          sync_client.shutdown
        end.join
        assert_equal "同期でも変更できます。", out3
      ensure
        client.shutdown
        server_task.stop
      end
    end

    assert_equal 4, received_payloads.length
    assert received_payloads[0]["cache_prompt"]
    assert_equal({ "enable_thinking" => false }, received_payloads[0]["chat_template_kwargs"])
    refute received_payloads[1].key?("chat_template_kwargs")
    refute received_payloads[2].key?("chat_template_kwargs")
    refute received_payloads[3].key?("chat_template_kwargs")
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
