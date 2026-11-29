CREATE TABLE "journal_notes" (
    "id" TEXT NOT NULL,
    "owner_id" TEXT NOT NULL,
    "pet_id" TEXT NOT NULL,
    "request_id" TEXT NOT NULL,
    "input_digest" TEXT NOT NULL,
    "text" TEXT NOT NULL,
    "source" TEXT NOT NULL,
    "occurred_at" TIMESTAMP(3) NOT NULL,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "journal_notes_pkey" PRIMARY KEY ("id")
);
CREATE UNIQUE INDEX "journal_notes_owner_id_request_id_key" ON "journal_notes"("owner_id", "request_id");
CREATE INDEX "journal_notes_owner_id_pet_id_occurred_at_id_idx" ON "journal_notes"("owner_id", "pet_id", "occurred_at" DESC, "id" DESC);
ALTER TABLE "journal_notes" ADD CONSTRAINT "journal_notes_owner_id_fkey" FOREIGN KEY ("owner_id") REFERENCES "users"("id") ON DELETE CASCADE ON UPDATE CASCADE;
ALTER TABLE "journal_notes" ADD CONSTRAINT "journal_notes_pet_id_fkey" FOREIGN KEY ("pet_id") REFERENCES "pets"("id") ON DELETE CASCADE ON UPDATE CASCADE;
