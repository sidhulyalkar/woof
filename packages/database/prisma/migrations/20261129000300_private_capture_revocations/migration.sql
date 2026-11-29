CREATE TABLE "private_capture_revocations" (
    "owner_id" TEXT NOT NULL,
    "kind" TEXT NOT NULL,
    "request_id" TEXT NOT NULL,
    "revoked_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "private_capture_revocations_pkey" PRIMARY KEY ("owner_id","kind","request_id")
);

ALTER TABLE "private_capture_revocations" ADD CONSTRAINT "private_capture_revocations_owner_id_fkey" FOREIGN KEY ("owner_id") REFERENCES "users"("id") ON DELETE CASCADE ON UPDATE CASCADE;
