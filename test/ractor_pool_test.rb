# frozen_string_literal: true

require_relative "test_helper"
require "async"

class RactorPoolTest < Minitest::Test
  def setup
    @pool = Ljack::RactorPool.new(size: 2)
  end

  def teardown
    @pool.shutdown
  end

  def test_rule_transform_preserves_inline_code_backslashes_and_urls
    input = '重要な点として、`a\\0b` と `\&\\1` と `foo.することができます` と https://example.com/test を使用することができます。'
    out = @pool.rule_transform(input)
    assert_equal '`a\\0b` と `\&\\1` と `foo.することができます` と https://example.com/test を使えます。', out
  end

  def test_pipeline_direct_mode_with_zero_workers_and_guards
    config = Ljack::Config.new(ractor_workers: 0, enable_rules: true, enable_onnx: false)
    pipeline = Ljack::Pipeline.new(config)
    begin
      assert_nil pipeline.ractor_pool
      assert_equal '`a\\0b` を使えます。', pipeline.transform('重要な点として、`a\\0b` を使用することができます。')

      # Verify number, negation, and ASCII guards directly
      refute pipeline.send(:valid_onnx_output?, "文字サイズは16pxです。", "文字サイズは32pxです。", [])
      refute pipeline.send(:valid_onnx_output?, "この設定は保存できます。", "この設定は保存できません。", [])
      refute pipeline.send(:valid_onnx_output?, "Devckerを使えます。", "Dockerを使えます。", [])
      assert pipeline.send(:valid_onnx_output?, "文字サイズは32pxです。", "文字サイズは32pxです。", [])
      assert pipeline.send(:valid_onnx_output?, "この設定は保存できません。", "この設定は保存できません。", [])
    ensure
      pipeline.shutdown
    end
  end

  def test_concurrent_calls_inside_async_do_not_block_fiber_scheduler
    results = nil
    other_fiber_ticks = 0

    Async do |task|
      ticker = task.async do
        5.times do
          other_fiber_ticks += 1
          sleep(0.005)
        end
      end

      jobs = 8.times.map do |i|
        task.async do
          @pool.rule_transform("テスト#{i}を実行することができます。")
        end
      end

      results = jobs.map(&:wait)
      ticker.wait
    end

    assert_equal 5, other_fiber_ticks
    assert_equal 8, results.length
    results.each_with_index do |res, i|
      assert_equal "テスト#{i}を実行できます。", res
    end
  end
end
