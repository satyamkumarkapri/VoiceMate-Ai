import React, { useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import {
  Accessibility,
  Activity,
  BarChart3,
  BookOpen,
  Brain,
  Cpu,
  Database,
  Eye,
  FileText,
  FolderOpen,
  HelpCircle,
  History,
  Home,
  Image,
  LogOut,
  Menu,
  Mic,
  Settings,
  Shield,
  Sparkles,
  User,
  Users,
  Video,
  X,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { useAccessibility } from '../context/AccessibilityContext';
import { SpeechControls } from './SpeechControls';

interface NavItem {
  to: string;
  label: string;
  icon: React.FC<{ className?: string }>;
  roles?: string[];
}

const NAV_GROUPS: { title: string; items: NavItem[] }[] = [
  {
    title: 'Study Workspace',
    items: [
      { to: '/dashboard', label: 'Student Dashboard', icon: Home },
      { to: '/voice', label: 'Voice Assistant', icon: Mic },
      { to: '/reader', label: 'Document Reader', icon: FileText },
      { to: '/documents', label: 'Uploaded Documents', icon: FolderOpen },
      { to: '/diagrams', label: 'Diagram Description', icon: Image },
      { to: '/lectures', label: 'Lecture Summarizer', icon: Video },
    ],
  },
  {
    title: 'AI Modules',
    items: [
      { to: '/module1', label: 'Module 1: Multimodal', icon: Sparkles },
      { to: '/module2', label: 'Module 2: Transformers', icon: Brain },
      { to: '/module3', label: 'Module 3: RAG Hub', icon: Database },
      { to: '/module4', label: 'Module 4: Offline AI', icon: Cpu },
    ],
  },
  {
    title: 'Training & Analytics',
    items: [
      { to: '/training', label: 'Model Training', icon: Activity },
      { to: '/evaluation', label: 'Evaluation Metrics', icon: BarChart3 },
      { to: '/history', label: 'Learning History', icon: History },
    ],
  },
  {
    title: 'Account & Roles',
    items: [
      { to: '/profile', label: 'Student Profile', icon: User },
      { to: '/mentor', label: 'Mentor Dashboard', icon: Users, roles: ['mentor', 'admin'] },
      { to: '/admin', label: 'Admin Dashboard', icon: Shield, roles: ['admin'] },
      { to: '/accessibility', label: 'Accessibility', icon: Accessibility },
      { to: '/settings', label: 'Settings', icon: Settings },
      { to: '/help', label: 'Help & Support', icon: HelpCircle },
    ],
  },
];

export const AppLayout: React.FC<{ title: string; children: React.ReactNode }> = ({ title, children }) => {
  const { user, logout } = useAuth();
  const { prefs, updatePrefs, announce } = useAccessibility();
  const location = useLocation();
  const navigate = useNavigate();
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const handleLogout = async () => {
    await logout();
    announce('You have been logged out.');
    navigate('/login');
  };

  return (
    <div className="min-h-screen flex flex-col">
      <a
        href="#main-content"
        className="sr-only-focusable fixed top-2 left-2 z-50 rounded-lg bg-[#0F1E36] px-4 py-2 text-white font-semibold"
      >
        Skip to main content
      </a>

      {/* Top Navigation Bar */}
      <header className="vm-card sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur px-4 py-3 shadow-sm">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setSidebarOpen((v) => !v)}
              className="lg:hidden rounded-lg border border-slate-300 p-2 hover:bg-slate-100 cursor-pointer"
              aria-label={sidebarOpen ? 'Close navigation menu' : 'Open navigation menu'}
              aria-expanded={sidebarOpen}
            >
              {sidebarOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
            <Link to="/dashboard" className="flex items-center gap-2 font-bold text-xl text-[#0F1E36]">
              <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#0D9488] text-white">
                <BookOpen className="h-5 w-5" aria-hidden="true" />
              </span>
              <span>VoiceMate AI</span>
            </Link>
          </div>

          <div className="flex items-center gap-2 sm:gap-3">
            <button
              type="button"
              onClick={() => {
                updatePrefs({ high_contrast: !prefs.high_contrast });
                announce(!prefs.high_contrast ? 'High contrast mode enabled' : 'High contrast mode disabled');
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 px-3 py-1.5 text-sm font-medium hover:bg-slate-100 cursor-pointer"
              aria-pressed={prefs.high_contrast}
              aria-label="Toggle high contrast mode"
            >
              <Eye className="h-4 w-4" aria-hidden="true" />
              <span className="hidden sm:inline">Contrast</span>
            </button>

            <Link
              to="/voice"
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#0D9488] px-3 py-1.5 text-sm font-semibold text-white hover:bg-[#0F766E]"
            >
              <Mic className="h-4 w-4" aria-hidden="true" />
              <span className="hidden sm:inline">Voice Mode</span>
            </Link>

            {user && (
              <button
                type="button"
                onClick={handleLogout}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 px-3 py-1.5 text-sm font-medium hover:bg-slate-100 cursor-pointer"
                aria-label="Log out"
              >
                <LogOut className="h-4 w-4" aria-hidden="true" />
                <span className="hidden sm:inline">Logout</span>
              </button>
            )}
          </div>
        </div>
      </header>

      <div className="mx-auto flex w-full max-w-7xl flex-1 gap-6 px-4 py-6">
        {/* Sidebar Navigation */}
        <aside
          className={`vm-sidebar ${
            sidebarOpen ? 'fixed inset-y-0 left-0 z-40 w-72 overflow-y-auto p-4 shadow-xl' : 'hidden'
          } lg:block lg:w-64 lg:shrink-0 rounded-2xl border border-slate-200 bg-white p-4 h-fit`}
          aria-label="Primary navigation"
        >
          {user && (
            <div className="mb-4 rounded-xl bg-[#FAF8F2] p-3 border border-slate-200">
              <p className="text-sm font-bold truncate">{user.full_name}</p>
              <p className="vm-muted text-xs text-slate-600 uppercase tracking-wider mt-0.5">{user.role}</p>
            </div>
          )}

          <nav className="space-y-5">
            {NAV_GROUPS.map((group) => {
              const visibleItems = group.items.filter(
                (item) => !item.roles || (user && item.roles.includes(user.role))
              );
              if (visibleItems.length === 0) return null;
              return (
                <div key={group.title}>
                  <h2 className="vm-muted mb-2 px-2 text-xs font-bold uppercase tracking-wider text-slate-500">
                    {group.title}
                  </h2>
                  <ul className="space-y-1">
                    {visibleItems.map((item) => {
                      const Icon = item.icon;
                      const active = location.pathname === item.to;
                      return (
                        <li key={item.to}>
                          <Link
                            to={item.to}
                            onClick={() => setSidebarOpen(false)}
                            className={`flex items-center gap-2.5 rounded-xl px-3 py-2 text-sm font-medium transition-colors ${
                              active
                                ? 'bg-[#0F1E36] text-white'
                                : 'hover:bg-slate-100'
                            }`}
                            aria-current={active ? 'page' : undefined}
                          >
                            <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                            <span>{item.label}</span>
                          </Link>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              );
            })}
          </nav>
        </aside>

        {/* Main Content */}
        <main id="main-content" className="flex-1 min-w-0 space-y-6" tabIndex={-1}>
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight">{title}</h1>
            <SpeechControls compact />
          </div>
          {children}
        </main>
      </div>
    </div>
  );
};
