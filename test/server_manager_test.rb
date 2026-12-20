# frozen_string_literal: true

require_relative "test_helper"

class ServerManagerTest < Minitest::Test
  def test_auto_preset_selection_for_mac_and_nvidia
    # M2 Air 8GB / 16GB -> 4b
    spec_m2_8 = Ljack::Llm::ServerManager.resolve_model_spec("auto", macos: true, mac_mem_gb: 8)
    assert_equal "4b", spec_m2_8.key
    assert_equal "unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M", spec_m2_8.hf_repo
    refute spec_m2_8.no_think

    spec_m2_16 = Ljack::Llm::ServerManager.resolve_model_spec("auto", macos: true, mac_mem_gb: 16)
    assert_equal "4b", spec_m2_16.key

    # Mac 24GB+ -> 8b
    spec_mac_24 = Ljack::Llm::ServerManager.resolve_model_spec("auto", macos: true, mac_mem_gb: 24)
    assert_equal "8b", spec_mac_24.key
    assert_equal "unsloth/Qwen3-8B-GGUF:Q4_K_M", spec_mac_24.hf_repo
    assert spec_mac_24.no_think

    # NVIDIA RTX 4060 Ti (8GB VRAM) -> 8b
    spec_gpu_8 = Ljack::Llm::ServerManager.resolve_model_spec("auto", macos: false, nvidia_vram_mib: 8188)
    assert_equal "8b", spec_gpu_8.key
    assert spec_gpu_8.no_think

    # Smaller GPU -> 4b
    spec_gpu_4 = Ljack::Llm::ServerManager.resolve_model_spec("auto", macos: false, nvidia_vram_mib: 4096)
    assert_equal "4b", spec_gpu_4.key
  end

  def test_explicit_preset_hf_repo_and_local_gguf_path
    spec_hf = Ljack::Llm::ServerManager.resolve_model_spec("bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M")
    assert_equal "bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M", spec_hf.hf_repo
    assert_nil spec_hf.local_path
    refute spec_hf.no_think

    Dir.mktmpdir do |dir|
      gguf = File.join(dir, "Qwen3-8B-Q4_K_M.gguf")
      File.write(gguf, "dummy")
      spec_local = Ljack::Llm::ServerManager.resolve_model_spec(gguf)
      assert_equal gguf, spec_local.local_path
      assert_nil spec_local.hf_repo
      assert spec_local.no_think
    end
  end

  def test_build_command_includes_gpu_kv_cache_and_speculative_flags
    config = Ljack::Config.new(speculative_decoding: true)
    mgr = Ljack::Llm::ServerManager.new(config)
    spec = Ljack::Llm::ServerManager.resolve_model_spec("8b")

    cmd = mgr.build_command(bin: "/usr/local/bin/llama-server", port: 18080, model_spec: spec)
    assert_equal(
      [
        "/usr/local/bin/llama-server",
        "--host", "127.0.0.1",
        "--port", "18080",
        "-ngl", "99",
        "-c", "2048",
        "-np", "1",
        "-fa", "on",
        "--spec-type", "ngram-simple",
        "-hf", "unsloth/Qwen3-8B-GGUF:Q4_K_M"
      ],
      cmd
    )

    config_no_spec = Ljack::Config.new(speculative_decoding: false)
    mgr_no_spec = Ljack::Llm::ServerManager.new(config_no_spec)
    cmd2 = mgr_no_spec.build_command(bin: "/usr/local/bin/llama-server", port: 18080, model_spec: spec)
    refute_includes cmd2, "--spec-type"
  end
end
