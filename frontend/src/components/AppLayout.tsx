import React, { useEffect, useState } from 'react';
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
  FileCode2,
  FolderOpen,
  Home,
  Image,
  Layers,
  LogOut,
  Menu,
  MessageSquare,
  Mic,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Server,
  Settings,
  Shield,
  Sparkles,
  Sun,
  Users,
  X,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { useAccessibility } from '../context/AccessibilityContext';
import { ReadPageButton } from './accessibility/ReadPageButton';
import { SpeechControls } from './SpeechControls';

interface NavItem {
  to: string;
  label: string;
  icon: React.FC<{ className?: string }>;
  roles?: string[];
}

const NAV_GROUPS: { title: string; items: NavItem[] }[] = [
  {
    title: 'Core Workspace',
    items: [
      { to: '/', label: 'Home', icon: Home },
      { to: '/chat', label: 'AI Chat', icon: MessageSquare },
      { to: '/search', label: 'Universal Search', icon: Search },
      { to: '/research', label: 'Deep Research', icon: Sparkles },
      { to: '/documents', label: 'Document Workspace', icon: FolderOpen },
      { to: '/voice', label: 'Voice Assistant', icon: Mic },
      { to: '/diagrams', label: 'Diagram Explainer', icon: Image },
    ],
  },
  {
    title: 'Six-Module AI Labs',
    items: [
      { to: '/labs/module1', label: 'I · GenAI & Tokens', icon: Layers },
      { to: '/labs/module2', label: 'II · Transformers', icon: Brain },
      { to: '/module3', label: 'III · RAG & Vectors', icon: Database },
      { to: '/labs/module4', label: 'IV · Prompt Studio', icon: FileCode2 },
      { to: '/labs/module5', label: 'V · Fine-Tuning', icon: Cpu },
      { to: '/labs/module6', label: 'VI · Platform & MCP', icon: Server },
    ],
  },
  {
    title: 'Evaluation & Account',
    items: [
      { to: '/evaluation', label: 'Evaluation Suite', icon: BarChart3 },
      { to: '/model-lab', label: 'Model Overview', icon: Activity },
      { to: '/accessibility', label: 'Accessibility', icon: Accessibility },
      { to: '/settings', label: 'Settings', icon: Settings },
      { to: '/mentor', label: 'Mentor View', icon: Users, roles: ['mentor', 'admin'] },
      { to: '/admin', label: 'Admin Console', icon: Shield, roles: ['admin'] },
    ],
  },
];

export const AppLayout: React.FC<{ title: string; subtitle?: string; children: React.ReactNode }> = ({
  title,
  subtitle,
  children,
}) => {
  const { user, logout } = useAuth();
  const { prefs, updatePrefs, announce } = useAccessibility();
  const location = useLocation();
  const navigate = useNavigate();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [desktopCollapsed, setDesktopCollapsed] = useState(false);

  useEffect(() => {
    setSidebarOpen(false);
  }, [location.pathname]);

  useEffect(() => {
    if (sidebarOpen) {
      document.body.style.overflow = 'hidden';
    } else {
      document.body.style.overflow = '';
    }
    return () => {
      document.body.style.overflow = '';
    };
  }, [sidebarOpen]);

  const handleLogout = async () => {
    await logout();
    announce('You have been logged out.');
    navigate('/login');
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#FAF8F2] text-[#0F1E36]">
      <a
        href="#main-content"
        className="sr-only-focusable fixed top-2 left-2 z-50 rounded-lg bg-[#0F1E36] px-4 py-2 text-white font-semibold"
      >
        Skip to main content
      </a>

      <header className="vm-card sticky top-0 z-30 border-b border-[#E2DDD2] bg-white/95 backdrop-blur px-3 sm:px-5 py-2.5">
        <div className="mx-auto flex max-w-[1600px] items-center justify-between gap-2 sm:gap-4">
          <div className="flex items-center gap-2 sm:gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setSidebarOpen((v) => !v)}
              className="lg:hidden rounded-lg border border-[#E2DDD2] p-2 hover:bg-[#F1ECE1] cursor-pointer min-h-[40px] min-w-[40px] flex items-center justify-center"
              aria-label={sidebarOpen ? 'Close navigation menu' : 'Open navigation menu'}
              aria-expanded={sidebarOpen}
            >
              {sidebarOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
            <button
              type="button"
              onClick={() => setDesktopCollapsed((v) => !v)}
              className="hidden lg:flex items-center justify-center rounded-lg border border-[#E2DDD2] p-2 hover:bg-[#F1ECE1] cursor-pointer"
              aria-label={desktopCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
              title={desktopCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            >
              {desktopCollapsed ? <PanelLeftOpen className="h-4 w-4" /> : <PanelLeftClose className="h-4 w-4" />}
            </button>
            <Link to="/" className="flex items-center gap-2 font-extrabold text-base sm:text-lg text-[#0F1E36] truncate">
              <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#4A6B41] text-white">
                <BookOpen className="h-4 w-4" aria-hidden="true" />
              </span>
              <span className="truncate">VoiceMate AI</span>
            </Link>
          </div>

          <div className="flex items-center gap-1.5 sm:gap-2 shrink-0">
            <button
              type="button"
              onClick={() => {
                const nextTheme = prefs.theme === 'dark' ? 'light' : 'dark';
                updatePrefs({ theme: nextTheme, high_contrast: false });
                announce(`${nextTheme === 'dark' ? 'Dark' : 'Light'} theme enabled`);
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#E2DDD2] px-2.5 sm:px-3 py-1.5 text-xs font-semibold hover:bg-[#F1ECE1] cursor-pointer min-h-[36px]"
              aria-pressed={prefs.theme === 'dark' && !prefs.high_contrast}
              aria-label="Toggle dark mode"
              title="Switch Light / Dark theme"
            >
              {prefs.theme === 'dark' && !prefs.high_contrast ? (
                <Sun className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <Moon className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              <span className="hidden lg:inline">{prefs.theme === 'dark' && !prefs.high_contrast ? 'Light' : 'Dark'}</span>
            </button>

            <button
              type="button"
              onClick={() => {
                updatePrefs({ high_contrast: !prefs.high_contrast });
                announce(!prefs.high_contrast ? 'High contrast mode enabled' : 'High contrast mode disabled');
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#E2DDD2] px-2.5 sm:px-3 py-1.5 text-xs font-semibold hover:bg-[#F1ECE1] cursor-pointer min-h-[36px]"
              aria-pressed={prefs.high_contrast}
              aria-label="Toggle high contrast mode"
            >
              <Eye className="h-3.5 w-3.5" aria-hidden="true" />
              <span className="hidden md:inline">Contrast</span>
            </button>

            <Link
              to="/voice"
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#0F766E] px-2.5 sm:px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#0D625C] min-h-[36px]"
              aria-label="Open Voice Assistant"
            >
              <Mic className="h-3.5 w-3.5" aria-hidden="true" />
              <span className="hidden sm:inline">Voice</span>
            </Link>

            {user && (
              <button
                type="button"
                onClick={handleLogout}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[#E2DDD2] px-2.5 sm:px-3 py-1.5 text-xs font-semibold hover:bg-[#F1ECE1] cursor-pointer min-h-[36px]"
                aria-label="Log out"
              >
                <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
                <span className="hidden md:inline">Logout</span>
              </button>
            )}
          </div>
        </div>
      </header>

      {sidebarOpen && (
        <div
          className="fixed inset-0 z-30 bg-slate-900/40 lg:hidden"
          onClick={() => setSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      <div className="mx-auto flex w-full max-w-[1600px] flex-1 gap-4 lg:gap-6 px-3 sm:px-5 py-4 sm:py-6">
        <aside
          className={`vm-sidebar ${
            sidebarOpen ? 'fixed inset-y-0 left-0 z-40 w-72 max-w-[85vw] overflow-y-auto p-4 shadow-2xl rounded-none' : 'hidden'
          } ${desktopCollapsed ? 'lg:hidden' : 'lg:block lg:w-60 xl:w-64 lg:shrink-0 lg:sticky lg:top-20 lg:max-h-[calc(100vh-6rem)] lg:overflow-y-auto rounded-2xl'} border border-[#E2DDD2] bg-white p-4 h-fit`}
          aria-label="Primary navigation"
        >
          <div className="flex items-center justify-between lg:hidden mb-3 pb-2 border-b border-[#E2DDD2]">
            <span className="font-extrabold text-sm text-[#0F1E36]">Navigation</span>
            <button
              type="button"
              onClick={() => setSidebarOpen(false)}
              className="rounded-lg p-1.5 hover:bg-[#F1ECE1] cursor-pointer"
              aria-label="Close navigation drawer"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
          {user && (
            <div className="vm-surface mb-4 rounded-xl bg-[#F1ECE1] px-3 py-2.5 border border-[#E2DDD2]">
              <p className="text-sm font-bold truncate">{user.full_name}</p>
              <p className="vm-muted text-[11px] font-semibold uppercase tracking-wider text-[#4A6B41]">{user.role}</p>
            </div>
          )}

          <nav className="space-y-4">
            {NAV_GROUPS.map((group) => {
              const visibleItems = group.items.filter(
                (item) => !item.roles || (user && item.roles.includes(user.role))
              );
              if (visibleItems.length === 0) return null;
              return (
                <div key={group.title}>
                  <h2 className="vm-muted mb-1.5 px-2 text-[11px] font-bold uppercase tracking-wider text-[#4A5568]">
                    {group.title}
                  </h2>
                  <ul className="space-y-0.5">
                    {visibleItems.map((item) => {
                      const Icon = item.icon;
                      const active = location.pathname === item.to;
                      return (
                        <li key={item.to}>
                          <Link
                            to={item.to}
                            title={item.label}
                            onClick={() => setSidebarOpen(false)}
                            className={`flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-sm font-medium transition-colors ${
                              active
                                ? 'bg-[#0F1E36] text-white font-semibold'
                                : 'hover:bg-[#F1ECE1] text-[#0F1E36]'
                            }`}
                            aria-current={active ? 'page' : undefined}
                          >
                            <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                            <span className="truncate">{item.label}</span>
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

        <main id="main-content" className="flex-1 min-w-0 space-y-5" tabIndex={-1}>
          <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between border-b border-[#E2DDD2] pb-3">
            <div>
              <h1 className="text-2xl font-extrabold tracking-tight">{title}</h1>
              {subtitle && <p className="vm-muted text-sm text-[#4A5568] mt-0.5">{subtitle}</p>}
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <ReadPageButton />
              <SpeechControls compact />
            </div>
          </div>
          {children}
        </main>
      </div>
    </div>
  );
};
