import { IsDateString, IsIn, IsOptional, IsString, IsUUID, MaxLength, MinLength } from 'class-validator';
import { IsPetIdentifier } from '../common/validation/pet-identifier';

export class CreateJournalNoteDto {
  @IsPetIdentifier()
  petId!: string;

  @IsUUID('4')
  requestId!: string;

  @IsString()
  @MinLength(1)
  @MaxLength(4000)
  text!: string;

  @IsIn(['TYPED', 'VOICE_REVIEWED'])
  source!: 'TYPED' | 'VOICE_REVIEWED';

  @IsOptional()
  @IsDateString()
  occurredAt?: string;
}

export class ListJournalNotesDto {
  @IsPetIdentifier()
  petId!: string;

  @IsOptional()
  @IsUUID()
  cursor?: string;
}
