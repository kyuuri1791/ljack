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

  def test_rule_transform_preserves_inline_code_and_urls
    input = "重要な点として、`foo.することができます` と https://example.com/test を使用することができます。"
    out = @pool.rule_transform(input)
    assert_equal "`foo.することができます` と https://example.com/test を使えます。", out
  end

  def test_select_greedy_runs_in_ractor_with_repetition_penalty
    logits = [0.1, 5.0, 4.0, 0.2]
    assert_equal 1, @pool.select_greedy(logits, [], repetition_penalty: 1.0)
    # Penalizing token 1 (5.0 / 2.0 = 2.5 < 4.0) should select token 2
    assert_equal 2, @pool.select_greedy(logits, [1], repetition_penalty: 2.0)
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
