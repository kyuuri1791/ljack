# frozen_string_literal: true

require "onnxruntime"
require_relative "tokenizer"
require_relative "logit_selector"

module Ljack
  module Onnx
    # Wraps OnnxRuntime's `OrtApi::Run` C function pointer with `blocking: true` so Ruby's
    # FFI releases the GVL during native ONNX Runtime execution, keeping `Async` Fiber loops
    # responsive even under concurrent SSE requests.
    module GvlReleasePatch
      def run_with_ort_values(output_names, input_feed, log_severity_level: nil, log_verbosity_level: nil, logid: nil, terminate: nil)
        input_tensor = ::FFI::MemoryPointer.new(:pointer, input_feed.size)
        input_tensor.write_array_of_pointer(input_feed.values)

        output_names ||= @outputs.map { |v| v[:name] }

        output_tensor = ::FFI::MemoryPointer.new(:pointer, output_names.size)
        refs = []
        input_node_names = create_node_names(input_feed.keys.map(&:to_s), refs)
        output_node_names = create_node_names(output_names.map(&:to_s), refs)

        run_options = ::OnnxRuntime::Pointer.new(api[:ReleaseRunOptions])
        check_status api[:CreateRunOptions].call(run_options.ref)

        check_status api[:RunOptionsSetRunLogSeverityLevel].call(run_options, log_severity_level) if log_severity_level
        check_status api[:RunOptionsSetRunLogVerbosityLevel].call(run_options, log_verbosity_level) if log_verbosity_level
        check_status api[:RunOptionsSetRunTag].call(run_options, logid) if logid
        check_status api[:RunOptionsSetTerminate].call(run_options) if terminate

        run_fn = (@_ljack_blocking_run ||= build_blocking_run_fn)
        check_status run_fn.call(
          @session,
          run_options,
          input_node_names,
          input_tensor,
          input_feed.size,
          output_node_names,
          output_names.size,
          output_tensor
        )

        output_tensor.read_array_of_pointer(output_names.size).map { |v| ::OnnxRuntime::OrtValue.new(v) }
      end

      private

      def build_blocking_run_fn
        raw_fn = api[:Run]
        if raw_fn.respond_to?(:address) && raw_fn.address != 0
          ::FFI::Function.new(
            :pointer,
            %i[pointer pointer pointer pointer size_t pointer size_t pointer],
            ::FFI::Pointer.new(raw_fn.address),
            blocking: true
          )
        else
          raw_fn
        end
      end
    end

    unless ::OnnxRuntime::InferenceSession.ancestors.include?(GvlReleasePatch)
      ::OnnxRuntime::InferenceSession.prepend(GvlReleasePatch)
    end

    # Pure Ruby autoregressive Seq2Seq inference loop on top of OnnxRuntime::InferenceSession.
    #
    # Supports Optimum-exported Encoder-Decoder models in 3 layouts:
    #   1. Merged KV-cache: encoder_model.onnx + decoder_model_merged.onnx (with `use_cache_branch`)
    #   2. Split KV-cache:  encoder_model.onnx + decoder_model.onnx + decoder_with_past_model.onnx
    #   3. Stateless:       encoder_model.onnx + decoder_model.onnx
    #
    # Keeps encoder_hidden_states and past_key_values as native OrtValue handles
    # across decoding steps to avoid costly Ruby Array round-trips.
    class Seq2Seq
      attr_reader :model_dir, :mode, :tokenizer, :encoder, :decoder, :decoder_with_past

      def initialize(model_dir, intra_op_num_threads: nil, logit_selector: nil)
        @model_dir = File.expand_path(model_dir)
        @tokenizer = Tokenizer.load(@model_dir)
        @logit_selector = logit_selector

        session_opts = { log_severity_level: 3 }
        session_opts[:intra_op_num_threads] = intra_op_num_threads if intra_op_num_threads

        encoder_path = find_onnx_file(%w[encoder_model_quantized.onnx encoder_model.onnx encoder.onnx])
        raise ArgumentError, "Encoder ONNX file not found in #{@model_dir}" unless encoder_path

        merged_decoder = find_onnx_file(%w[decoder_model_merged_quantized.onnx decoder_model_merged.onnx])
        plain_decoder = find_onnx_file(%w[decoder_model_quantized.onnx decoder_model.onnx decoder.onnx])
        past_decoder = find_onnx_file(%w[decoder_with_past_model_quantized.onnx decoder_with_past_model.onnx])

        @encoder = ::OnnxRuntime::InferenceSession.new(encoder_path, **session_opts)

        if merged_decoder
          @mode = :merged_kv_cache
          @decoder = ::OnnxRuntime::InferenceSession.new(merged_decoder, **session_opts)
          @decoder_with_past = nil
        elsif plain_decoder && past_decoder
          @mode = :split_kv_cache
          @decoder = ::OnnxRuntime::InferenceSession.new(plain_decoder, **session_opts)
          @decoder_with_past = ::OnnxRuntime::InferenceSession.new(past_decoder, **session_opts)
        elsif plain_decoder
          @mode = :stateless
          @decoder = ::OnnxRuntime::InferenceSession.new(plain_decoder, **session_opts)
          @decoder_with_past = nil
        else
          raise ArgumentError, "Decoder ONNX file not found in #{@model_dir}"
        end

        detect_tensor_names!
      end

      def inspect_model
        info = {
          model_dir: @model_dir,
          mode: @mode,
          special_tokens: {
            pad_token_id: @tokenizer.pad_token_id,
            eos_token_id: @tokenizer.eos_token_id,
            decoder_start_token_id: @tokenizer.decoder_start_token_id
          },
          encoder: {
            inputs: @encoder.inputs,
            outputs: @encoder.outputs
          },
          decoder: {
            inputs: @decoder.inputs,
            outputs: @decoder.outputs
          }
        }
        if @decoder_with_past
          info[:decoder_with_past] = {
            inputs: @decoder_with_past.inputs,
            outputs: @decoder_with_past.outputs
          }
        end
        info
      end

      def generate(text, max_new_tokens: 128, repetition_penalty: 1.0, min_copy_margin: 0.0)
        return "" if text.nil? || text.empty?

        input_ids, attention_mask = @tokenizer.encode(text)
        return "" if input_ids.empty?

        # Step 1: Run Encoder once (keep output as OrtValue!)
        enc_feed = {}
        enc_feed[@enc_input_ids_name] = [input_ids]
        enc_feed[@enc_attention_mask_name] = [attention_mask] if @enc_attention_mask_name

        enc_outputs = @encoder.run([@enc_hidden_output_name], enc_feed, output_type: :ort_value)
        encoder_hidden_states = enc_outputs.first
        enc_mask_ort = ::OnnxRuntime::OrtValue.from_array([attention_mask], element_type: :int64)

        # Step 2: Pure Ruby Autoregressive Decoder Loop
        decoder_ids = [@tokenizer.decoder_start_token_id]
        past_kv = nil
        gen_logp = 0.0
        track_logp = min_copy_margin && min_copy_margin > 0.0

        max_new_tokens.times do |step|
          logits_ort, past_kv = run_decoder_step(
            step: step,
            decoder_ids: decoder_ids,
            encoder_hidden_states: encoder_hidden_states,
            encoder_attention_mask: enc_mask_ort,
            past_kv: past_kv
          )

          last_logits = extract_last_step_logits(logits_ort)
          next_id = select_next_token(last_logits, decoder_ids, repetition_penalty: repetition_penalty)
          gen_logp += token_log_prob(last_logits, next_id) if track_logp

          break if next_id == @tokenizer.eos_token_id

          decoder_ids << next_id
        end

        # Strip initial decoder_start_token_id before decoding
        generated_only = decoder_ids[1..] || []

        # Step 3: Optional GEC Copy-Margin Gate.
        # Only runs a single teacher-forced decoder pass when the model actually edited the input;
        # rejects low-confidence 50/50 hallucinations (e.g. stray particle insertion).
        if track_logp
          source_without_eos = input_ids.last == @tokenizer.eos_token_id ? input_ids[0...-1] : input_ids
          if generated_only != source_without_eos
            copy_logp = score_copy_log_prob(input_ids, encoder_hidden_states, enc_mask_ort)
            return text if (gen_logp - copy_logp) < min_copy_margin
          end
        end

        @tokenizer.decode(generated_only, skip_special_tokens: true)
      end

      private

      def find_onnx_file(candidates)
        candidates.each do |name|
          path = File.join(@model_dir, name)
          return path if File.exist?(path)
        end
        nil
      end

      def detect_tensor_names!
        enc_in = @encoder.inputs.map { |i| i[:name] }
        enc_out = @encoder.outputs.map { |o| o[:name] }

        @enc_input_ids_name = enc_in.find { |n| n.include?("input_ids") } || enc_in.first
        @enc_attention_mask_name = enc_in.find { |n| n.include?("attention_mask") }
        @enc_hidden_output_name = enc_out.find { |n| n.include?("hidden_state") } || enc_out.first

        dec_in = @decoder.inputs.map { |i| i[:name] }
        dec_out = @decoder.outputs.map { |o| o[:name] }

        @dec_input_ids_name = dec_in.find { |n| n.include?("input_ids") } || dec_in.first
        @dec_enc_hidden_name = dec_in.find { |n| n.include?("encoder_hidden_states") }
        @dec_enc_mask_name = dec_in.find { |n| n.include?("encoder_attention_mask") }
        @dec_use_cache_name = dec_in.find { |n| n == "use_cache_branch" }
        @dec_logits_name = dec_out.find { |n| n.include?("logits") } || dec_out.first

        @dec_past_inputs = @decoder.inputs.select { |i| i[:name].start_with?("past_key_values.") }
        @dec_present_outputs = dec_out.select { |n| n.start_with?("present.") }

        if @decoder_with_past
          p_in = @decoder_with_past.inputs.map { |i| i[:name] }
          p_out = @decoder_with_past.outputs.map { |o| o[:name] }
          @past_dec_input_ids_name = p_in.find { |n| n.include?("input_ids") } || p_in.first
          @past_dec_enc_hidden_name = p_in.find { |n| n.include?("encoder_hidden_states") }
          @past_dec_enc_mask_name = p_in.find { |n| n.include?("encoder_attention_mask") }
          @past_dec_past_inputs = @decoder_with_past.inputs.select { |i| i[:name].start_with?("past_key_values.") }
          @past_dec_logits_name = p_out.find { |n| n.include?("logits") } || p_out.first
          @past_dec_present_outputs = p_out.select { |n| n.start_with?("present.") }
        end
      end

      def run_decoder_step(step:, decoder_ids:, encoder_hidden_states:, encoder_attention_mask:, past_kv:)
        case @mode
        when :stateless
          feed = {}
          feed[@dec_input_ids_name] = [decoder_ids]
          feed[@dec_enc_hidden_name] = encoder_hidden_states if @dec_enc_hidden_name
          feed[@dec_enc_mask_name] = encoder_attention_mask if @dec_enc_mask_name

          out = @decoder.run([@dec_logits_name], feed, output_type: :ort_value)
          [out.first, nil]

        when :split_kv_cache
          if step == 0 || past_kv.nil?
            feed = {}
            feed[@dec_input_ids_name] = [decoder_ids]
            feed[@dec_enc_hidden_name] = encoder_hidden_states if @dec_enc_hidden_name
            feed[@dec_enc_mask_name] = encoder_attention_mask if @dec_enc_mask_name

            out_names = [@dec_logits_name] + @dec_present_outputs
            outs = @decoder.run(out_names, feed, output_type: :ort_value)
            [outs.first, map_present_to_past(@dec_present_outputs, outs[1..], nil)]
          else
            feed = {}
            feed[@past_dec_input_ids_name] = [[decoder_ids.last]]
            feed[@past_dec_enc_hidden_name] = encoder_hidden_states if @past_dec_enc_hidden_name
            feed[@past_dec_enc_mask_name] = encoder_attention_mask if @past_dec_enc_mask_name
            @past_dec_past_inputs.each do |inp|
              feed[inp[:name]] = past_kv.fetch(inp[:name])
            end

            out_names = [@past_dec_logits_name] + @past_dec_present_outputs
            outs = @decoder_with_past.run(out_names, feed, output_type: :ort_value)
            [outs.first, map_present_to_past(@past_dec_present_outputs, outs[1..], past_kv)]
          end

        when :merged_kv_cache
          use_past = step > 0 && !past_kv.nil?
          feed = {}
          feed[@dec_input_ids_name] = use_past ? [[decoder_ids.last]] : [decoder_ids]
          feed[@dec_enc_hidden_name] = encoder_hidden_states if @dec_enc_hidden_name
          feed[@dec_enc_mask_name] = encoder_attention_mask if @dec_enc_mask_name
          feed[@dec_use_cache_name] = [use_past] if @dec_use_cache_name

          @dec_past_inputs.each do |inp|
            feed[inp[:name]] = use_past ? past_kv.fetch(inp[:name]) : empty_kv_tensor(inp)
          end

          out_names = [@dec_logits_name] + @dec_present_outputs
          outs = @decoder.run(out_names, feed, output_type: :ort_value)
          [outs.first, map_present_to_past(@dec_present_outputs, outs[1..], past_kv)]
        end
      end

      def map_present_to_past(present_names, present_values, prev_past)
        updated = prev_past ? prev_past.dup : {}
        present_names.each_with_index do |name, idx|
          past_name = name.sub(/\Apresent\./, "past_key_values.")
          # Encoder cross-attention KV caches remain constant after step 0 in split/merged T5
          if prev_past && past_name.include?(".encoder.") && prev_past[past_name]
            next
          end
          updated[past_name] = present_values[idx]
        end
        updated
      end

      def empty_kv_tensor(input_meta)
        shape = input_meta[:shape].map.with_index do |dim, idx|
          if dim.is_a?(Integer) && dim > 0
            dim
          elsif idx == 0
            1 # batch_size = 1
          else
            0 # empty sequence length for step 0
          end
        end
        element_type = input_meta[:type] == "tensor(float16)" ? :float16 : :float
        ::OnnxRuntime::OrtValue.from_shape_and_type(shape, element_type)
      end

      def extract_last_step_logits(logits_ort)
        shape = logits_ort.shape
        if shape.length == 3 && logits_ort.element_type == :float
          _batch, seq_len, vocab_size = shape
          offset_bytes = (seq_len - 1) * vocab_size * 4
          logits_ort.data_ptr.get_array_of_float(offset_bytes, vocab_size)
        else
          # Fallback for non-float32 or non-3D logits
          arr = logits_ort.to_ruby
          arr.dig(0, -1) || arr.flatten
        end
      end

      def select_next_token(last_logits, decoder_ids, repetition_penalty:)
        if @logit_selector
          @logit_selector.call(last_logits, decoder_ids, repetition_penalty)
        else
          LogitSelector.select_greedy(last_logits, decoder_ids, repetition_penalty: repetition_penalty)
        end
      end

      def score_copy_log_prob(input_ids, encoder_hidden_states, encoder_attention_mask)
        target_ids = input_ids.last == @tokenizer.eos_token_id ? input_ids : (input_ids + [@tokenizer.eos_token_id])
        dec_in = [@tokenizer.decoder_start_token_id] + target_ids[0...-1]

        feed = {}
        feed[@dec_input_ids_name] = [dec_in]
        feed[@dec_enc_hidden_name] = encoder_hidden_states if @dec_enc_hidden_name
        feed[@dec_enc_mask_name] = encoder_attention_mask if @dec_enc_mask_name
        if @mode == :merged_kv_cache
          feed[@dec_use_cache_name] = [false] if @dec_use_cache_name
          @dec_past_inputs.each { |inp| feed[inp[:name]] = empty_kv_tensor(inp) }
        end

        logits_ort = @decoder.run([@dec_logits_name], feed, output_type: :ort_value).first
        shape = logits_ort.shape
        copy_logp = 0.0

        if shape.length == 3 && logits_ort.element_type == :float
          _b, _seq_len, vocab = shape
          data_ptr = logits_ort.data_ptr
          target_ids.each_with_index do |tid, step|
            row = data_ptr.get_array_of_float(step * vocab * 4, vocab)
            copy_logp += token_log_prob(row, tid)
          end
        else
          arr = logits_ort.to_ruby[0]
          target_ids.each_with_index do |tid, step|
            copy_logp += token_log_prob(arr[step], tid)
          end
        end

        copy_logp
      end

      def token_log_prob(logits, token_id)
        max_l = -Float::INFINITY
        i = 0
        len = logits.length
        while i < len
          v = logits[i]
          max_l = v if v > max_l
          i += 1
        end

        cutoff = max_l - 25.0
        sum_exp = 0.0
        i = 0
        while i < len
          v = logits[i]
          sum_exp += Math.exp(v - max_l) if v > cutoff
          i += 1
        end

        (logits[token_id] - max_l) - Math.log(sum_exp)
      end
    end
  end
end
