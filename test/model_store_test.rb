# frozen_string_literal: true

require_relative "test_helper"
require "async"
require "async/http/server"
require "async/http/endpoint"
require "rubygems/package"
require "zlib"

class ModelStoreTest < Minitest::Test
  def create_tar_gz_from_dir(src_dir, archive_path, top_dir: "ljack-t5-small-onnx")
    File.open(archive_path, "wb") do |file|
      Zlib::GzipWriter.wrap(file) do |gz|
        Gem::Package::TarWriter.new(gz) do |tar|
          Dir.children(src_dir).sort.each do |name|
            full = File.join(src_dir, name)
            next unless File.file?(full)

            data = File.binread(full)
            tar.add_file_simple("#{top_dir}/#{name}", 0o644, data.bytesize) do |io|
              io.write(data)
            end
          end
        end
      end
    end
  end

  def test_github_release_url_helpers
    assert_equal(
      "https://github.com/kyuuril/ljack/releases/latest/download/ljack-t5-small-onnx.tar.gz",
      Ljack::ModelStore.github_release_url("kyuuril/ljack")
    )
    assert_equal(
      "https://github.com/kyuuril/ljack/releases/download/v0.1.0/custom.tar.gz",
      Ljack::ModelStore.github_release_url("kyuuril/ljack", tag: "v0.1.0", asset: "custom.tar.gz")
    )
  end

  def test_download_and_extract_follows_redirect_and_installs_valid_model
    Dir.mktmpdir do |tmp|
      src_model = File.join(tmp, "src_model")
      Ljack::Onnx::DemoModelBuilder.build(src_model)

      tarball_path = File.join(tmp, "model.tar.gz")
      create_tar_gz_from_dir(src_model, tarball_path)
      tarball_bytes = File.binread(tarball_path)
      expected_sha = Digest::SHA256.hexdigest(tarball_bytes)

      dest_dir = File.join(tmp, "installed_model")
      server_url = "http://127.0.0.1:18991"

      # Serve a 302 redirect on /latest -> /blob.tar.gz + sidecar .sha256 just like GitHub Releases
      server_thread = Thread.new do
        Async do |task|
          ep = Async::HTTP::Endpoint.parse(server_url)
          server = Async::HTTP::Server.for(ep) do |req|
            if req.path == "/latest"
              Protocol::HTTP::Response[302, { "location" => "#{server_url}/blob.tar.gz" }, []]
            elsif req.path == "/latest.sha256"
              Protocol::HTTP::Response[200, { "content-type" => "text/plain" }, ["#{expected_sha}  model.tar.gz\n"]]
            elsif req.path == "/blob.tar.gz"
              Protocol::HTTP::Response[
                200,
                { "content-type" => "application/gzip", "content-length" => tarball_bytes.bytesize.to_s },
                [tarball_bytes]
              ]
            else
              Protocol::HTTP::Response[404, {}, ["not found"]]
            end
          end

          st = task.async { server.run }
          sleep 0.6
          st.stop
        end
      end

      sleep 0.05
      installed = Ljack::ModelStore.download_and_extract("#{server_url}/latest", dest_dir: dest_dir, io: nil)

      # Verify mismatching explicit SHA-256 is rejected before extraction
      bad_dest = File.join(tmp, "bad_model")
      err = assert_raises(Ljack::Error) do
        Ljack::ModelStore.download_and_extract(
          "#{server_url}/latest",
          dest_dir: bad_dest,
          expected_sha256: "0" * 64,
          io: nil
        )
      end
      assert_includes err.message, "SHA-256 mismatch"
      refute Dir.exist?(bad_dest)

      server_thread.join(2)

      assert_equal dest_dir, installed
      assert Ljack::ModelStore.valid_model_dir?(dest_dir)

      # Verify installed ONNX model actually runs
      model = Ljack::Onnx::Seq2Seq.new(dest_dir)
      assert_equal "この機能を使えます。", model.generate("重要な点として、この機能を使用することができます。", max_new_tokens: 32)
    end
  end

  def test_extract_rejects_path_traversal
    Dir.mktmpdir do |tmp|
      bad_archive = File.join(tmp, "evil.tar.gz")
      File.open(bad_archive, "wb") do |file|
        Zlib::GzipWriter.wrap(file) do |gz|
          Gem::Package::TarWriter.new(gz) do |tar|
            tar.add_file_simple("../escaped.txt", 0o644, 4) { |io| io.write("evil") }
          end
        end
      end

      err = assert_raises(Ljack::Error) do
        Ljack::ModelStore.extract_tar_gz(bad_archive, File.join(tmp, "out"))
      end
      assert_includes err.message, "unsafe archive path"
    end
  end
end
