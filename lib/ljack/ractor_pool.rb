# frozen_string_literal: true

require_relative "text/masker"
require_relative "text/rule_naturalizer"
require_relative "onnx/logit_selector"

module Ljack
  # Persistent Ruby 4.0 Ractor worker pool built on `Ractor::Port`.
  #
  # Because `Ractor::Port#receive` blocks the OS thread (and would otherwise stall
  # `Async`'s Fiber scheduler), replies are collected by a tiny dedicated dispatcher
  # Thread in the main Ractor and delivered to waiting callers via per-job `IO.pipe`
  # wakeups — making `#call` 100% non-blocking inside `Async` Fibers while also
  # working seamlessly in plain synchronous Ruby code.
  class RactorPool
    attr_reader :size

    def initialize(size: 2)
      raise ArgumentError, "size must be >= 1" if size < 1

      @size = size
      @reply_port = Ractor::Port.new
      @mutex = Mutex.new
      @pending = {}
      @next_job_id = 0
      @rr_index = 0
      @closed = false

      @workers = []
      @inboxes = []

      start_workers!
      start_dispatcher_thread!
    end

    # Dispatch a Pure Ruby operation to a worker Ractor and wait non-blockingly for the result.
    # Supported ops:
    #   :preprocess        -> { text: String, apply_rules: Boolean } => [masked_text, placeholders]
    #   :postprocess       -> { text: String, placeholders: Array }  => restored_text
    #   :rule_transform    -> { text: String }                       => rewritten_text
    #   :select_greedy     -> { logits: Array, generated_ids: Array, repetition_penalty: Float } => Integer
    def call(op, payload)
      raise "RactorPool is closed" if @closed

      reader, writer = IO.pipe
      job_id = nil
      inbox = nil

      @mutex.synchronize do
        @next_job_id += 1
        job_id = @next_job_id
        @pending[job_id] = { writer: writer, result: nil, error: nil }
        inbox = @inboxes[@rr_index % @inboxes.length]
        @rr_index += 1
      end

      inbox.send([job_id, op, payload, @reply_port])

      # Reading 1 byte from IO.pipe yields cleanly to Async's Fiber scheduler if active!
      reader.read(1)
      reader.close

      entry = @mutex.synchronize { @pending.delete(job_id) }
      raise entry[:error] if entry[:error]

      entry[:result]
    end

    def preprocess(text, apply_rules: true)
      call(:preprocess, { text: text, apply_rules: apply_rules })
    end

    def postprocess(text, placeholders, apply_rules: false)
      call(:postprocess, { text: text, placeholders: placeholders, apply_rules: apply_rules })
    end

    def rule_transform(text)
      call(:rule_transform, { text: text })
    end

    def select_greedy(logits, generated_ids = nil, repetition_penalty: 1.0)
      call(
        :select_greedy,
        {
          logits: logits,
          generated_ids: generated_ids,
          repetition_penalty: repetition_penalty
        }
      )
    end

    def shutdown
      return if @closed

      @closed = true
      @inboxes.each do |inbox|
        inbox.send(:shutdown)
      rescue StandardError
        nil
      end
      @workers.each do |w|
        w.join
      rescue StandardError
        nil
      end
      @reply_port.send(:shutdown) rescue nil
      @dispatcher&.join(2)
      @reply_port.close rescue nil
    end

    private

    def start_workers!
      ready_port = Ractor::Port.new

      @size.times do |idx|
        worker = Ractor.new(ready_port, idx) do |rport, _worker_id|
          inbox = Ractor::Port.new
          rport.send(inbox)

          loop do
            msg = inbox.receive
            break if msg == :shutdown

            job_id, op, payload, reply_port = msg
            begin
              result =
                case op
                when :preprocess
                  masked, placeholders = Ljack::Text::Masker.mask(payload[:text])
                  masked = Ljack::Text::RuleNaturalizer.call(masked) if payload[:apply_rules]
                  [masked, placeholders]
                when :postprocess
                  text = payload[:text]
                  text = Ljack::Text::RuleNaturalizer.call(text) if payload[:apply_rules]
                  Ljack::Text::Masker.unmask(text, payload[:placeholders])
                when :rule_transform
                  masked, placeholders = Ljack::Text::Masker.mask(payload[:text])
                  rewritten = Ljack::Text::RuleNaturalizer.call(masked)
                  Ljack::Text::Masker.unmask(rewritten, placeholders)
                when :select_greedy
                  Ljack::Onnx::LogitSelector.select_greedy(
                    payload[:logits],
                    payload[:generated_ids],
                    repetition_penalty: payload[:repetition_penalty]
                  )
                else
                  raise ArgumentError, "Unknown RactorPool op: #{op.inspect}"
                end

              reply_port.send([job_id, :ok, result])
            rescue => e
              reply_port.send([job_id, :error, "#{e.class}: #{e.message}"])
            end
          end
        end

        @workers << worker
        @inboxes << ready_port.receive
      end

      ready_port.close
    end

    def start_dispatcher_thread!
      @dispatcher = Thread.new do
        loop do
          msg = @reply_port.receive
          break if msg == :shutdown

          job_id, status, value = msg
          writer = nil

          @mutex.synchronize do
            entry = @pending[job_id]
            next unless entry

            if status == :ok
              entry[:result] = value
            else
              entry[:error] = RuntimeError.new(value)
            end
            writer = entry[:writer]
          end

          if writer
            begin
              writer.write("1")
              writer.close
            rescue IOError
              nil
            end
          end
        end
      rescue Ractor::ClosedError
        nil
      end
      @dispatcher.abort_on_exception = false
    end
  end
end
