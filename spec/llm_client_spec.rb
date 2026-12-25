# frozen_string_literal: true

require "spec_helper"
require "async"
require "async/http/server"
require "async/http/endpoint"
require "json"
require "socket"

RSpec.describe Ljack::Llm::Client do
  def allocate_port
    s = TCPServer.new("127.0.0.1", 0)
    port = s.addr[1]
    s.close
    port
  end

  it "normalizes endpoint URL and uses the fixed system prompt" do
    c1 = described_class.new(Ljack::Config.new(llm_url: "http://127.0.0.1:8080"))
    expect(c1.endpoint_url).to eq("http://127.0.0.1:8080/v1/chat/completions")
    expect(c1.system_prompt).to eq(Ljack::Llm::Prompt::DEFAULT_SYSTEM_PROMPT)

    c2 = described_class.new(Ljack::Config.new(llm_url: "http://127.0.0.1:8080/v1/"))
    expect(c2.endpoint_url).to eq("http://127.0.0.1:8080/v1/chat/completions")
  end

  it "handles async and sync requests while stripping <think> blocks" do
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

      client = described_class.new(Ljack::Config.new(llm_url: llm_url))

      begin
        out1 = client.generate("設定を変更することができます。")
        expect(out1).to eq("設定を変更できます。")

        out2 = nil
        Thread.new do
          sync_client = described_class.new(Ljack::Config.new(llm_url: llm_url))
          out2 = sync_client.generate("同期でも変更することができます。")
          sync_client.shutdown
        end.join
        expect(out2).to eq("同期でも変更できます。")
      ensure
        client.shutdown
        server_task.stop
      end
    end

    expect(received_payloads.length).to eq(2)
    expect(received_payloads[0]["cache_prompt"]).to be(true)
    expect(received_payloads[1]["cache_prompt"]).to be(true)
    expect(received_payloads[0]["logit_bias"]).to eq({ "143617" => -described_class::REWRITE_BIAS })
    expect(received_payloads[0]["messages"].last["content"]).to eq("設定を変更することができます。")
  end

  it "supports keep marker, rewrite prefix, and logit_bias" do
    port = allocate_port
    llm_url = "http://127.0.0.1:#{port}/v1"
    received_payloads = []

    Async do |task|
      ep = Async::HTTP::Endpoint.parse("http://127.0.0.1:#{port}")
      server = Async::HTTP::Server.for(ep) do |req|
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

      server_task = task.async { server.run }
      sleep(0.05)

      client = described_class.new(Ljack::Config.new(llm_url: llm_url))
      begin
        kept = client.generate("これはすでに自然な技術日本語です。")
        expect(kept).to eq("これはすでに自然な技術日本語です。")

        rewritten = client.generate("この引数は上限を指定するために使用されます。")
        expect(rewritten).to eq("この引数で上限を指定します。")

        with_check = client.generate("チェック項目 ✓ は完了しています。")
        expect(with_check).to eq("チェック項目 ✓ は完了しています。")
      ensure
        client.shutdown
        server_task.stop
      end
    end

    expect(received_payloads[0]["logit_bias"]).to eq({ "143617" => -described_class::REWRITE_BIAS })
    expect(received_payloads[1]["logit_bias"]).to eq({ "143617" => -described_class::REWRITE_BIAS })
    expect(received_payloads[2]["logit_bias"]).to be_nil
  end

  it "rejects rewrites whose edited tokens fall below MIN_EDIT_LOGPROB while ignoring copied tokens" do
    port = allocate_port
    llm_url = "http://127.0.0.1:#{port}/v1"

    Async do |task|
      ep = Async::HTTP::Endpoint.parse("http://127.0.0.1:#{port}")
      server = Async::HTTP::Server.for(ep) do |req|
        body = JSON.parse(req.body.join)
        msg = body["messages"].last["content"]
        if msg.include?("オフライン総当たり")
          reply = "→人が考えた文字列は、オフライン総当たりで見つかる"
          toks = [
            { "token" => "→", "logprob" => -0.2 },
            { "token" => "人が考えた文字列は、オフライン総当たりで", "logprob" => -0.01 },
            { "token" => "見", "logprob" => -1.65 },
            { "token" => "つかる", "logprob" => -0.1 }
          ]
        else
          reply = "→再利用検知時に例外が発生すると、失効処理までロールバックされます。"
          toks = [
            { "token" => "→", "logprob" => -0.1 },
            { "token" => "再利用検知時に例外", "logprob" => -1.80 }, # low lp on copied span is ignored
            { "token" => "が発生すると", "logprob" => -0.15 },
            { "token" => "、失効処理までロールバックされます。", "logprob" => -0.01 }
          ]
        end

        Protocol::HTTP::Response[
          200,
          { "content-type" => "application/json" },
          [JSON.generate("choices" => [{ "message" => { "content" => reply }, "logprobs" => { "content" => toks } }])]
        ]
      end

      server_task = task.async { server.run }
      sleep(0.05)

      client = described_class.new(Ljack::Config.new(llm_url: llm_url))
      begin
        uncertain = "人が考えた文字列は、オフライン総当たりで破られる"
        expect(client.generate(uncertain)).to eq(uncertain)

        confident = "再利用検知時に例外を投げると、失効処理までロールバックされます。"
        expect(client.generate(confident)).to eq("再利用検知時に例外が発生すると、失効処理までロールバックされます。")
      ensure
        client.shutdown
        server_task.stop
      end
    end
  end

  it "returns nil on connection error so pipeline falls back" do
    port = allocate_port
    config = Ljack::Config.new(llm_url: "http://127.0.0.1:#{port}/v1", llm_timeout: 1.0)
    pipeline = Ljack::Pipeline.new(config)

    input = "文字の大きさを32pxに設定することができます。"
    out = nil
    expect do
      out = pipeline.transform(input)
    end.to output(include("[ljack llm warning]")).to_stderr
    expect(out).to eq(input)
  ensure
    pipeline&.shutdown
  end
end
