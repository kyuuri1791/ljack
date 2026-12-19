# frozen_string_literal: true

$LOAD_PATH.unshift File.expand_path("../lib", __dir__)
require "ljack"
require_relative "support/tiny_onnx_fixture"
require "minitest/autorun"
require "tmpdir"
