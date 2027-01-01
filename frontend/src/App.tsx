import React, { Suspense, lazy } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { AccessibilityProvider } from './context/AccessibilityContext';
import { AuthProvider } from './context/AuthContext';
import { ProtectedRoute } from './components/ProtectedRoute';
import { ErrorBoundary } from './components/ErrorBoundary';
import { CommandPalette } from './components/CommandPalette';

const LandingPage = lazy(() => import('./pages/LandingPage').then((m) => ({ default: m.LandingPage })));
const AIChatPage = lazy(() => import('./pages/AIChatPage').then((m) => ({ default: m.AIChatPage })));
const SearchPage = lazy(() => import('./pages/SearchPage').then((m) => ({ default: m.SearchPage })));
const DeepResearchPage = lazy(() => import('./pages/DeepResearchPage').then((m) => ({ default: m.DeepResearchPage })));
const ModelLabPage = lazy(() => import('./pages/ModelLabPage').then((m) => ({ default: m.ModelLabPage })));
const Module1GenAILabPage = lazy(() => import('./pages/Module1GenAILabPage').then((m) => ({ default: m.Module1GenAILabPage })));
const Module2TransformerLabPage = lazy(() => import('./pages/Module2TransformerLabPage').then((m) => ({ default: m.Module2TransformerLabPage })));
const PromptStudioPage = lazy(() => import('./pages/PromptStudioPage').then((m) => ({ default: m.PromptStudioPage })));
const FineTuningLabPage = lazy(() => import('./pages/FineTuningLabPage').then((m) => ({ default: m.FineTuningLabPage })));
const PlatformOpsPage = lazy(() => import('./pages/PlatformOpsPage').then((m) => ({ default: m.PlatformOpsPage })));
const LoginPage = lazy(() => import('./pages/LoginPage').then((m) => ({ default: m.LoginPage })));
const RegisterPage = lazy(() => import('./pages/RegisterPage').then((m) => ({ default: m.RegisterPage })));
const ForgotPasswordPage = lazy(() => import('./pages/ForgotPasswordPage').then((m) => ({ default: m.ForgotPasswordPage })));
const StudentDashboard = lazy(() => import('./pages/StudentDashboard').then((m) => ({ default: m.StudentDashboard })));
const VoiceAssistantPage = lazy(() => import('./pages/VoiceAssistantPage').then((m) => ({ default: m.VoiceAssistantPage })));
const DocumentReaderPage = lazy(() => import('./pages/DocumentReaderPage').then((m) => ({ default: m.DocumentReaderPage })));
const UploadedDocumentsPage = lazy(() => import('./pages/UploadedDocumentsPage').then((m) => ({ default: m.UploadedDocumentsPage })));
const DiagramDescriptionPage = lazy(() => import('./pages/DiagramDescriptionPage').then((m) => ({ default: m.DiagramDescriptionPage })));
const LectureSummarizerPage = lazy(() => import('./pages/LectureSummarizerPage').then((m) => ({ default: m.LectureSummarizerPage })));
const Module1Dashboard = lazy(() => import('./pages/Module1Dashboard').then((m) => ({ default: m.Module1Dashboard })));
const Module2Dashboard = lazy(() => import('./pages/Module2Dashboard').then((m) => ({ default: m.Module2Dashboard })));
const Module3RAGHub = lazy(() => import('./pages/Module3RAGHub').then((m) => ({ default: m.Module3RAGHub })));
const Module4OfflineStudio = lazy(() => import('./pages/Module4OfflineStudio').then((m) => ({ default: m.Module4OfflineStudio })));
const ModelTrainingDashboard = lazy(() => import('./pages/ModelTrainingDashboard').then((m) => ({ default: m.ModelTrainingDashboard })));
const EvaluationDashboard = lazy(() => import('./pages/EvaluationDashboard').then((m) => ({ default: m.EvaluationDashboard })));
const LearningHistoryPage = lazy(() => import('./pages/LearningHistoryPage').then((m) => ({ default: m.LearningHistoryPage })));
const StudentProfilePage = lazy(() => import('./pages/StudentProfilePage').then((m) => ({ default: m.StudentProfilePage })));
const MentorDashboard = lazy(() => import('./pages/MentorDashboard').then((m) => ({ default: m.MentorDashboard })));
const AdminDashboard = lazy(() => import('./pages/AdminDashboard').then((m) => ({ default: m.AdminDashboard })));
const SettingsPage = lazy(() => import('./pages/SettingsPage').then((m) => ({ default: m.SettingsPage })));
const AccessibilitySettingsPage = lazy(() => import('./pages/AccessibilitySettingsPage').then((m) => ({ default: m.AccessibilitySettingsPage })));
const HelpSupportPage = lazy(() => import('./pages/HelpSupportPage').then((m) => ({ default: m.HelpSupportPage })));

export function App() {
  return (
    <ErrorBoundary>
      <AccessibilityProvider>
        <AuthProvider>
          <BrowserRouter>
            <CommandPalette />
            <Suspense fallback={<div className="flex min-h-screen items-center justify-center text-base font-semibold bg-[#FAF8F2] text-[#0F1E36]" role="status">Loading VoiceMate AI...</div>}>
            <Routes>
              <Route path="/" element={<LandingPage />} />
              <Route path="/login" element={<LoginPage />} />
              <Route path="/register" element={<RegisterPage />} />
              <Route path="/forgot-password" element={<ForgotPasswordPage />} />

              {/* Core Product */}
              <Route path="/dashboard" element={<ProtectedRoute><StudentDashboard /></ProtectedRoute>} />
              <Route path="/chat" element={<ProtectedRoute><AIChatPage /></ProtectedRoute>} />
              <Route path="/search" element={<ProtectedRoute><SearchPage /></ProtectedRoute>} />
              <Route path="/research" element={<ProtectedRoute><DeepResearchPage /></ProtectedRoute>} />
              <Route path="/voice" element={<ProtectedRoute><VoiceAssistantPage /></ProtectedRoute>} />
              <Route path="/reader" element={<ProtectedRoute><DocumentReaderPage /></ProtectedRoute>} />
              <Route path="/documents" element={<ProtectedRoute><UploadedDocumentsPage /></ProtectedRoute>} />
              <Route path="/diagrams" element={<ProtectedRoute><DiagramDescriptionPage /></ProtectedRoute>} />
              <Route path="/lectures" element={<ProtectedRoute><LectureSummarizerPage /></ProtectedRoute>} />

              {/* Six-Module Syllabus Labs */}
              <Route path="/labs/module1" element={<ProtectedRoute><Module1GenAILabPage /></ProtectedRoute>} />
              <Route path="/labs/module2" element={<ProtectedRoute><Module2TransformerLabPage /></ProtectedRoute>} />
              <Route path="/module3" element={<ProtectedRoute><Module3RAGHub /></ProtectedRoute>} />
              <Route path="/labs/module4" element={<ProtectedRoute><PromptStudioPage /></ProtectedRoute>} />
              <Route path="/labs/module5" element={<ProtectedRoute><FineTuningLabPage /></ProtectedRoute>} />
              <Route path="/labs/module6" element={<ProtectedRoute><PlatformOpsPage /></ProtectedRoute>} />

              {/* Existing Legacy Dashboards preserved */}
              <Route path="/model-lab" element={<ProtectedRoute><ModelLabPage /></ProtectedRoute>} />
              <Route path="/module1" element={<ProtectedRoute><Module1Dashboard /></ProtectedRoute>} />
              <Route path="/module2" element={<ProtectedRoute><Module2Dashboard /></ProtectedRoute>} />
              <Route path="/module4" element={<ProtectedRoute><Module4OfflineStudio /></ProtectedRoute>} />
              <Route path="/training" element={<ProtectedRoute><ModelTrainingDashboard /></ProtectedRoute>} />
              <Route path="/evaluation" element={<ProtectedRoute><EvaluationDashboard /></ProtectedRoute>} />
              <Route path="/history" element={<ProtectedRoute><LearningHistoryPage /></ProtectedRoute>} />
              <Route path="/profile" element={<ProtectedRoute><StudentProfilePage /></ProtectedRoute>} />
              <Route path="/mentor" element={<ProtectedRoute roles={['mentor', 'admin']}><MentorDashboard /></ProtectedRoute>} />
              <Route path="/admin" element={<ProtectedRoute roles={['admin']}><AdminDashboard /></ProtectedRoute>} />
              <Route path="/settings" element={<ProtectedRoute><SettingsPage /></ProtectedRoute>} />
              <Route path="/accessibility" element={<ProtectedRoute><AccessibilitySettingsPage /></ProtectedRoute>} />
              <Route path="/help" element={<ProtectedRoute><HelpSupportPage /></ProtectedRoute>} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </Suspense>
        </BrowserRouter>
      </AuthProvider>
    </AccessibilityProvider>
    </ErrorBoundary>
  );
}

export default App;
