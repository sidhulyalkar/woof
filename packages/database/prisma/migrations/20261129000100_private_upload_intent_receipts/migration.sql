-- Optional owner-scoped upload request receipts. Legacy rows remain unchanged.
ALTER TABLE "media_assets"
  ADD COLUMN "upload_request_id" TEXT,
  ADD COLUMN "upload_request_digest" TEXT;

CREATE UNIQUE INDEX "media_assets_owner_id_upload_request_id_key"
  ON "media_assets"("owner_id", "upload_request_id");
