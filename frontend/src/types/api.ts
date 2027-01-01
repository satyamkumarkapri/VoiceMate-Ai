export type UserRole = 'student' | 'mentor' | 'admin';

export interface AccessibilityPreferences {
  font_size: 'normal' | 'large' | 'xlarge';
  high_contrast: boolean;
  theme?: 'light' | 'dark';
  reduced_motion?: boolean;
  tts_enabled: boolean;
  speech_rate: number;
  preferred_voice: string;
  keyboard_hints: boolean;
  auto_speak_answers: boolean;
}

export interface UserPublic {
  id: string;
  email: string;
  full_name: string;
  role: UserRole;
  is_active: boolean;
  accessibility: AccessibilityPreferences;
  created_at: string;
}

export interface AuthResponse {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_in_minutes: number;
  user: UserPublic;
}

export interface LearningHistoryItem {
  id?: string;
  user_id: string;
  module: string;
  action: string;
  input_summary: string;
  output_summary: string;
  metadata: Record<string, unknown>;
  created_at: string;
}

export interface Module1TextResponse {
  answer: string;
  structured_for_audio: {
    introduction: string;
    main_points: string[];
    conclusion: string;
  };
  model_used?: string;
}

export interface Module1AudioResponse {
  transcript: string;
  answer: string;
  structured_for_audio?: {
    introduction: string;
    main_points: string[];
    conclusion: string;
  };
}

export interface Module1VideoResponse {
  summary: string;
  key_points: string[];
  transcript?: string;
  frames_analyzed?: number;
}

export interface Module1ImageResponse {
  description: string;
  labels: string[];
  reading_order: string[];
  ocr_text?: string;
  diagram_type?: string;
  title?: string;
  relationships?: string[];
  overall_explanation?: string;
  important_observations?: string[];
  easy_summary?: string;
  ocr_uncertain_notes?: string;
  provider_used?: string;
  model_used?: string;
  image_dimensions?: string;
  latency_ms?: number | null;
}

export interface ModelRegistryItem {
  name: string;
  version: string;
  architecture: string;
  status: string;
  device: string;
  available: boolean;
  last_evaluation: string;
  checkpoint: string;
}

export interface RAGSource {
  document: string;
  page: number;
  content: string;
  score?: number;
}

export interface RAGQueryResponse {
  answer: string;
  sources: RAGSource[];
  retrieved_chunks: string[];
  confidence: number | null;
}

export interface Module4ExplainResponse {
  original_text: string;
  simplified_explanation: string;
  model_used: string;
  provider_used?: string;
  offline_mode: boolean;
  adapter_loaded: boolean;
  tts_audio_ready: boolean;
  latency_ms?: number | null;
}

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  timestamp: string;
  dependencies: Record<string, string>;
}
