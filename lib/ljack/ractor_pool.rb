# frozen_string_literal: true

require_relative "text/masker"
require_relative "text/rule_naturalizer"

module Ljack
  # Persistent Ruby 4.0 Ractor worker pool built on `Ractor::Port`.
  #
  # Because `Ractor::Port#receive` blocks the OS thread (and would otherwise stall
  # `Async`'s Fiber scheduler), replies are collected by a dedicated dispatcher Thread
  # in the main Ractor and delivered via Fiber-scheduler-aware `Thread::Queue` wakeups
  # (zero `IO.pipe` file descriptors per job).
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
    #   :preprocess     -> { text: String, apply_rules: Boolean } => [masked_text, placeholders]
    #   :postprocess    -> { text: String, placeholders: Array, apply_rules: Boolean } => restored_text
    #   :rule_transform -> { text: String } => rewritten_text
    def call(op, payload)
      raise "RactorPool is closed" if @closed

      reply_queue = Thread::Queue.new
      job_id = nil
      inbox = nil

      @mutex.synchronize do
        @next_job_id += 1
        job_id = @next_job_id
        @pending[job_id] = reply_queue
        inbox = @inboxes[@rr_index % @inboxes.length]
        @rr_index += 1
      end

      inbox.send([job_id, op, payload, @reply_port])

      # Yields cleanly to Async's Fiber scheduler if active, with zero pipe FDs!
      status, value = reply_queue.pop
      raise RuntimeError.new(value) if status == :error

      value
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
          reply_queue = @mutex.synchronize { @pending.delete(job_id) }
          reply_queue << [status, value] if reply_queue
        end
      rescue Ractor::ClosedError
        nil
      end
      @dispatcher.abort_on_exception = false
    end
  end
end
