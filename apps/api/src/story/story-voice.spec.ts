import type { INestApplication } from '@nestjs/common';
import { Test } from '@nestjs/testing';
import * as request from 'supertest';
import { JwtAuthGuard } from '../auth/guards/jwt-auth.guard';
import { StoryEnabledGuard } from './story-enabled.guard';
import { ConfigService } from '@nestjs/config';
import { StoryVoiceController, StoryVoiceService } from './story-voice';

function service(enabled = true) {
  const config = {
    get: jest.fn((key: string) => {
      if (key === 'ENABLE_STORY_VOICE_NOTES') return enabled ? 'true' : 'false';
      if (key === 'CARTESIA_API_KEY') return 'test-secret';
      return undefined;
    }),
  };
  return new StoryVoiceService(config as unknown as ConfigService);
}

function file(mimetype = 'audio/webm', buffer = Buffer.from([0x1a, 0x45, 0xdf, 0xa3, 1])) {
  return { mimetype, buffer } as Express.Multer.File;
}

describe('StoryVoiceService', () => {
  afterEach(() => jest.restoreAllMocks());

  it('fails closed when voice transcription is disabled', async () => {
    const fetchMock = jest.spyOn(global, 'fetch');
    await expect(service(false).transcribe(file())).rejects.toThrow('not enabled');
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('rejects unsupported bytes before making a provider request', async () => {
    const fetchMock = jest.spyOn(global, 'fetch');
    await expect(service().transcribe(file('audio/webm', Buffer.from('invalid')))).rejects.toThrow(
      'Unsupported voice recording format'
    );
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('returns a review-only transcript with provider provenance', async () => {
    const fetchMock = jest.spyOn(global, 'fetch').mockResolvedValue({
      ok: true,
      json: async () => ({ text: '  Shasta returned on cue.  ' }),
    } as Response);
    expect(await service().transcribe(file())).toEqual({
      text: 'Shasta returned on cue.',
      provider: 'cartesia',
      model: 'ink-whisper',
      language: 'en',
      reviewRequired: true,
    });
    const [url, options] = fetchMock.mock.calls[0];
    expect(url).toBe('https://api.cartesia.ai/stt');
    expect(options?.headers).toMatchObject({ Authorization: 'Bearer test-secret' });
    expect((options?.body as FormData).get('model')).toBe('ink-whisper');
    expect((options?.body as FormData).get('language')).toBe('en');
  });

  it('does not reveal upstream response or credential details on failure', async () => {
    jest.spyOn(global, 'fetch').mockRejectedValue(new Error('test-secret private note'));
    await expect(service().transcribe(file())).rejects.toThrow('Voice transcription unavailable');
  });
});

describe('StoryVoiceController multipart boundary', () => {
  let app: INestApplication;
  const transcribe = jest.fn().mockResolvedValue({ text: 'Reviewed draft' });

  beforeAll(async () => {
    const module = await Test.createTestingModule({
      controllers: [StoryVoiceController],
      providers: [{ provide: StoryVoiceService, useValue: { transcribe } }],
    })
      .overrideGuard(JwtAuthGuard)
      .useValue({ canActivate: () => true })
      .overrideGuard(StoryEnabledGuard)
      .useValue({ canActivate: () => true })
      .compile();
    app = module.createNestApplication();
    await app.init();
  });

  afterAll(async () => {
    await app.close();
  });

  beforeEach(() => transcribe.mockClear());

  it('accepts exactly one multipart audio file', async () => {
    await request(app.getHttpServer())
      .post('/story/voice/transcribe')
      .attach('file', Buffer.from([0x1a, 0x45, 0xdf, 0xa3, 1]), {
        filename: 'note.webm',
        contentType: 'audio/webm',
      })
      .expect(201)
      .expect({ text: 'Reviewed draft' });
    expect(transcribe).toHaveBeenCalledTimes(1);
  });

  it('rejects unexpected fields and extra files before calling transcription', async () => {
    await request(app.getHttpServer())
      .post('/story/voice/transcribe')
      .field('unexpected', 'value')
      .attach('file', Buffer.from('audio'), 'note.webm')
      .expect(400);
    await request(app.getHttpServer())
      .post('/story/voice/transcribe')
      .attach('file', Buffer.from('audio'), 'note.webm')
      .attach('file', Buffer.from('extra'), 'extra.webm')
      .expect(400);
    expect(transcribe).not.toHaveBeenCalled();
  });
});
