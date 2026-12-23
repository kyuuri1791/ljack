# frozen_string_literal: true

require "spec_helper"

RSpec.describe Ljack::Llm::ServerManager do
  it "uses Qwen3-4B Q6_K and default LoRA in the default model spec" do
    spec = described_class.resolve_model_spec
    expect(spec.filename).to eq("Qwen3-4B-Instruct-2507-Q6_K.gguf")
    expect(spec.local_path).to end_with("/models/Qwen3-4B-Instruct-2507-Q6_K.gguf")
    expect(spec.default_lora_asset).to eq(described_class::DEFAULT_LORA_ASSET)
    expect(spec.download_url).not_to be_nil
  end

  it "resolves custom local GGUF paths without download URLs" do
    Dir.mktmpdir do |dir|
      gguf = File.join(dir, "custom.gguf")
      File.write(gguf, "dummy")
      spec_local = described_class.resolve_model_spec(gguf)
      expect(spec_local.local_path).to eq(gguf)
      expect(spec_local.download_url).to be_nil
      expect(spec_local.default_lora_asset).to be_nil
    end
  end

  it "builds llama-server commands with local model and LoRA flags" do
    config = Ljack::Config.new(speculative_decoding: true)
    mgr = described_class.new(config)
    spec = described_class.resolve_model_spec

    cmd_lora = mgr.build_command(
      bin: "/usr/local/bin/llama-server",
      port: 18080,
      model_spec: spec,
      lora_path: "/tmp/ljack-qwen3-4b-lora.gguf"
    )
    expect(cmd_lora).to eq(
      [
        "/usr/local/bin/llama-server",
        "--host", "127.0.0.1",
        "--port", "18080",
        "-ngl", "99",
        "-c", "1024",
        "-np", "1",
        "-fa", "on",
        "--spec-type", "ngram-simple",
        "--lora", "/tmp/ljack-qwen3-4b-lora.gguf",
        "-m", spec.local_path
      ]
    )

    config_no_spec = Ljack::Config.new(speculative_decoding: false)
    mgr_no_spec = described_class.new(config_no_spec)
    cmd2 = mgr_no_spec.build_command(bin: "/usr/local/bin/llama-server", port: 18080, model_spec: spec, lora_path: nil)
    expect(cmd2).not_to include("--spec-type")
    expect(cmd2).not_to include("--lora")
  end

  it "auto-downloads missing default assets on first run and reuses cache" do
    Dir.mktmpdir do |dir|
      fake_bin = File.join(dir, "llama-server")
      fake_model = File.join(dir, "model.gguf")
      fake_lora = File.join(dir, "lora.gguf")
      calls = []

      spec = described_class::ModelSpec.new(
        filename: "Qwen3-4B-Instruct-2507-Q6_K.gguf",
        download_url: "https://example.com/model.gguf",
        local_path: fake_model,
        label: "Test Q6_K",
        default_lora_asset: "ljack-qwen3-4b-lora.gguf"
      )

      klass = Class.new(described_class) do
        define_singleton_method(:find_binary) { |_explicit = nil| File.executable?(fake_bin) ? fake_bin : nil }
        define_singleton_method(:linux?) { false }
        define_singleton_method(:install_binary!) do |**_opts|
          calls << :install_binary
          File.write(fake_bin, "#!/bin/sh\n")
          File.chmod(0o755, fake_bin)
          fake_bin
        end
        define_singleton_method(:resolve_model_spec) { |_arg = nil| spec }
        define_singleton_method(:download_model!) do |s, **_opts|
          calls << :download_model
          File.write(s.local_path, "gguf")
          s.local_path
        end
        define_singleton_method(:default_lora_path) { |_asset| fake_lora }
        define_singleton_method(:download_lora!) do |dest_path:, **_opts|
          calls << :download_lora
          File.write(dest_path, "lora")
          dest_path
        end
      end

      mgr = klass.new(Ljack::Config.new, io: nil)
      bin_out, spec_out, lora_out = mgr.ensure_assets!

      expect(calls).to eq([:install_binary, :download_model, :download_lora])
      expect(bin_out).to eq(fake_bin)
      expect(spec_out.local_path).to eq(fake_model)
      expect(lora_out).to eq(fake_lora)

      # Second run when cached must not trigger any network downloads
      calls.clear
      mgr2 = klass.new(Ljack::Config.new, io: nil)
      mgr2.ensure_assets!
      expect(calls).to be_empty
    end
  end

  it "raises immediately for missing explicit custom paths" do
    mgr_bad_model = described_class.new(
      Ljack::Config.new(llama_server_bin: "/bin/sh", llm_model: "/nonexistent/custom.gguf"),
      io: nil
    )
    expect { mgr_bad_model.ensure_assets! }.to raise_error(Ljack::Error)

    Dir.mktmpdir do |dir|
      custom_model = File.join(dir, "custom.gguf")
      File.write(custom_model, "dummy")
      mgr_bad_lora = described_class.new(
        Ljack::Config.new(llama_server_bin: "/bin/sh", llm_model: custom_model, lora_path: "/nonexistent/custom-lora.gguf"),
        io: nil
      )
      expect { mgr_bad_lora.ensure_assets! }.to raise_error(Ljack::Error)
    end
  end
end
