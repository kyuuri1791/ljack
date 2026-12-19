# frozen_string_literal: true

require "digest"
require "fileutils"
require "net/http"
require "uri"
require "zlib"
require "rubygems/package"

module Ljack
  # Manages local ONNX model cache (~/.cache/ljack/models/...) and Pure Ruby
  # HTTP(S) .tar.gz download + extraction (supporting GitHub Releases redirects).
  module ModelStore
    DEFAULT_MODEL_NAME = "ljack-t5-small-onnx"
    DEFAULT_ASSET_NAME = "ljack-t5-small-onnx.tar.gz"
    MAX_REDIRECTS = 10

    module_function

    def cache_root
      base = ENV["XDG_CACHE_HOME"]
      base = File.join(Dir.home, ".cache") if base.nil? || base.empty?
      File.join(base, "ljack", "models")
    end

    def default_model_dir(name = DEFAULT_MODEL_NAME)
      File.join(cache_root, name)
    end

    # Auto-detect an installed ONNX model directory if the user didn't pass --model.
    # Search order:
    #   1. ENV["LJACK_MODEL_DIR"]
    #   2. ./models/ljack-t5-small-onnx (repo-local)
    #   3. ~/.cache/ljack/models/ljack-t5-small-onnx (global cache)
    def resolve_default_model_dir
      candidates = [
        ENV["LJACK_MODEL_DIR"],
        File.expand_path("models/#{DEFAULT_MODEL_NAME}", Dir.pwd),
        default_model_dir
      ].compact.reject(&:empty?)

      candidates.find { |dir| valid_model_dir?(dir) }
    end

    def valid_model_dir?(dir)
      return false unless dir && Dir.exist?(dir)

      has_encoder = %w[encoder_model_quantized.onnx encoder_model.onnx encoder.onnx].any? do |f|
        File.exist?(File.join(dir, f))
      end
      has_tokenizer = File.exist?(File.join(dir, "tokenizer.json")) ||
                      File.exist?(File.join(dir, "simple_vocab.json"))
      has_encoder && has_tokenizer
    end

    def github_release_url(repo, tag: nil, asset: DEFAULT_ASSET_NAME)
      if tag && !tag.empty?
        "https://github.com/#{repo}/releases/download/#{tag}/#{asset}"
      else
        "https://github.com/#{repo}/releases/latest/download/#{asset}"
      end
    end

    # Downloads a .tar.gz archive from `url` (following HTTP redirects), optionally verifies
    # its SHA-256 checksum (via explicit `expected_sha256` or automatic `<url>.sha256` sidecar),
    # and extracts the ONNX model files cleanly into `dest_dir`.
    def download_and_extract(url, dest_dir: default_model_dir, expected_sha256: nil, verify_sidecar: true, io: $stderr)
      FileUtils.mkdir_p(File.dirname(dest_dir))
      tmp_archive = "#{dest_dir}.download.tar.gz"
      tmp_extract = "#{dest_dir}.extract.tmp"

      begin
        io.puts("[ljack] Downloading #{url} ...") if io
        download_file(url, tmp_archive, io: io)

        checksum = expected_sha256
        if (checksum.nil? || checksum.empty?) && verify_sidecar
          checksum = fetch_sidecar_sha256("#{url}.sha256", io: io)
        end

        if checksum && !checksum.empty?
          verify_sha256!(tmp_archive, checksum)
          io.puts("[ljack] SHA-256 verified: #{checksum.downcase}") if io
        end

        FileUtils.rm_rf(tmp_extract)
        FileUtils.mkdir_p(tmp_extract)
        io.puts("[ljack] Extracting archive ...") if io
        extract_tar_gz(tmp_archive, tmp_extract)

        # Handle tarballs that wrap files inside a single top-level directory
        extracted_root = locate_model_root(tmp_extract)
        unless valid_model_dir?(extracted_root)
          raise Ljack::Error, "Downloaded archive does not contain a valid ONNX model (missing encoder .onnx or tokenizer.json)"
        end

        FileUtils.rm_rf(dest_dir)
        FileUtils.mv(extracted_root, dest_dir)
        io.puts("[ljack] Model installed to #{dest_dir}") if io
        dest_dir
      ensure
        FileUtils.rm_f(tmp_archive)
        FileUtils.rm_rf(tmp_extract)
      end
    end

    def verify_sha256!(path, expected_hex)
      expected = expected_hex.to_s.strip.split(/\s+/).first.to_s.downcase
      unless expected.match?(/\A[0-9a-f]{64}\z/)
        raise Ljack::Error, "Invalid SHA-256 checksum format: #{expected_hex.inspect}"
      end

      actual = Digest::SHA256.file(path).hexdigest
      unless actual == expected
        raise Ljack::Error, "SHA-256 mismatch for #{path}: expected #{expected}, got #{actual}"
      end

      actual
    end

    def fetch_sidecar_sha256(sidecar_url, io: nil)
      tmp = "#{cache_root}.sidecar.#{Process.pid}.tmp"
      FileUtils.mkdir_p(File.dirname(tmp))
      download_file(sidecar_url, tmp, io: nil)
      content = File.read(tmp, encoding: "UTF-8").strip
      hex = content.split(/\s+/).first
      hex if hex && hex.match?(/\A[0-9a-fA-F]{64}\z/)
    rescue StandardError
      nil
    ensure
      FileUtils.rm_f(tmp) if tmp
    end

    def download_file(url, dest_path, io: $stderr, redirects_left: MAX_REDIRECTS)
      raise Ljack::Error, "Too many HTTP redirects while downloading #{url}" if redirects_left <= 0

      uri = URI.parse(url)
      unless uri.is_a?(URI::HTTP) || uri.is_a?(URI::HTTPS)
        raise ArgumentError, "Unsupported URL scheme: #{url}"
      end

      http = Net::HTTP.new(uri.host, uri.port)
      http.use_ssl = (uri.scheme == "https")
      http.open_timeout = 15
      http.read_timeout = 120

      request = Net::HTTP::Get.new(uri.request_uri)
      request["User-Agent"] = "ljack/#{Ljack::VERSION}"

      http.start do |conn|
        conn.request(request) do |response|
          case response
          when Net::HTTPRedirection
            location = response["location"]
            raise Ljack::Error, "Redirect without Location header" unless location

            next_url = URI.join(url, location).to_s
            return download_file(next_url, dest_path, io: io, redirects_left: redirects_left - 1)
          when Net::HTTPSuccess
            total = response["content-length"]&.to_i
            downloaded = 0
            last_report = 0

            File.open(dest_path, "wb") do |file|
              response.read_body do |chunk|
                file.write(chunk)
                downloaded += chunk.bytesize
                if io && total && total > 0
                  pct = (downloaded * 100) / total
                  if pct >= last_report + 10 || downloaded == total
                    last_report = pct
                    mb = (downloaded / (1024.0 * 1024.0)).round(1)
                    total_mb = (total / (1024.0 * 1024.0)).round(1)
                    io.puts("[ljack]   #{pct}% (#{mb} / #{total_mb} MB)")
                  end
                end
              end
            end
          else
            raise Ljack::Error, "HTTP #{response.code} #{response.message} while downloading #{url}"
          end
        end
      end

      dest_path
    end

    def extract_tar_gz(archive_path, dest_dir)
      expanded_dest = File.expand_path(dest_dir)

      File.open(archive_path, "rb") do |file|
        Zlib::GzipReader.wrap(file) do |gz|
          Gem::Package::TarReader.new(gz) do |tar|
            tar.each do |entry|
              next if entry.full_name == "./" || entry.full_name == "."

              target = File.expand_path(entry.full_name, expanded_dest)
              unless target == expanded_dest || target.start_with?("#{expanded_dest}/")
                raise Ljack::Error, "Refusing to extract unsafe archive path: #{entry.full_name}"
              end

              if entry.directory?
                FileUtils.mkdir_p(target)
              elsif entry.file?
                FileUtils.mkdir_p(File.dirname(target))
                File.open(target, "wb") do |out|
                  while (buf = entry.read(65_536))
                    out.write(buf)
                  end
                end
              end
            end
          end
        end
      end
    end

    def locate_model_root(dir)
      return dir if valid_model_dir?(dir)

      subdirs = Dir.children(dir)
        .map { |name| File.join(dir, name) }
        .select { |p| File.directory?(p) }

      subdirs.find { |sub| valid_model_dir?(sub) } || dir
    end
  end
end
