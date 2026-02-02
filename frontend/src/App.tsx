import { useState, useEffect } from 'react';
import { Sidebar } from './components/Sidebar';
import { ChatInterface } from './components/ChatInterface';
import { SettingsModal } from './components/SettingsModal';
import type { Chat, Message } from './services/api';
import { chatApi } from './services/api';

function App() {
  const [chats, setChats] = useState<Chat[]>([]);
  const [currentChatId, setCurrentChatId] = useState<number | null>(null);
  const [currentChat, setCurrentChat] = useState<Chat | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [streamingMessage, setStreamingMessage] = useState('');
  const [streamingSteps, setStreamingSteps] = useState<string[]>([]);
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const [settings, setSettings] = useState({
    alpha: 0.6,
    topK: 15,
    rerankThreshold: 0.45,
    tavilyKey: '',
    theme: 'glass' as 'glass' | 'modern' | 'minimal'
  });

  useEffect(() => {
    fetchChats();
  }, []);

  useEffect(() => {
    if (currentChatId) {
      loadChat(currentChatId);
    }
  }, [currentChatId]);

  const fetchChats = async () => {
    const res = await chatApi.listChats();
    setChats(res.data);
    if (!currentChatId && res.data.length > 0) {
      setCurrentChatId(res.data[0].id);
    }
  };

  const loadChat = async (id: number) => {
    const res = await chatApi.getChat(id);
    setCurrentChat(res.data);
  };

  const handleSaveSettings = async (newSettings: any) => {
    // 1. Update local state
    setSettings(newSettings);

    // 2. Persist to backend .env if key changed
    if (newSettings.tavilyKey !== settings.tavilyKey) {
      try {
        await fetch('http://localhost:8000/system/settings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            tavily_api_key: newSettings.tavilyKey,
            alpha: newSettings.alpha,
            top_k: newSettings.topK,
            rerank_threshold: newSettings.rerankThreshold
          }),
        });
        console.log("System settings persisted to .env");
      } catch (e) {
        console.error("Failed to persist settings:", e);
      }
    }
  };

  const handleCreateChat = async () => {
    const res = await chatApi.createChat(`New Chat ${chats.length + 1}`);
    await fetchChats();
    setCurrentChatId(res.data.id);
  };

  const handleRenameChat = async (id: number, title: string) => {
    await chatApi.updateChat(id, title);
    await fetchChats();
  };

  const handleDeleteChat = async (id: number) => {
    await chatApi.deleteChat(id);
    if (currentChatId === id) {
      setCurrentChatId(null);
      setCurrentChat(null);
    }
    await fetchChats();
  };

  const handleSendMessage = async (query: string, strategy: string = 'auto') => {
    if (!currentChatId) return;

    setIsLoading(true);
    setStreamingMessage('');
    setStreamingSteps([]);

    // Temporary user message for optimistic UI
    const userMsg: Message = { role: 'user', content: query };
    if (currentChat) {
      setCurrentChat({ ...currentChat, messages: [...currentChat.messages, userMsg] });
    }

    // Limit history to last 10 messages to keep prompts efficient
    const history = (currentChat?.messages || [])
      .slice(-10)
      .map(m => ({ role: m.role, content: m.content }));

    try {
      // Use fetch for SSE
      const response = await fetch(`http://localhost:8000/chats/${currentChatId}/message`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query,
          strategy,
          history,
          alpha: settings.alpha,
          top_k: settings.topK,
          rerank_threshold: settings.rerankThreshold,
          tavily_api_key: settings.tavilyKey || undefined
        }),
      });

      if (!response.body) return;
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            const dataStr = line.slice(6);
            if (!dataStr) continue;
            try {
              const data = JSON.parse(dataStr);
              if (data.type === 'answer') {
                setStreamingMessage(data.content);
              } else if (data.type === 'status') {
                setStreamingSteps(prev => [...prev, data.content]);
              } else if (data.type === 'verification') {
                // Optionally show verification status during/after stream
                console.log("Verification report received:", data.content);
              } else if (data.type === 'sources') {
                // Not showing streaming sources yet
              }
            } catch (e) {
              console.error("Error parsing SSE data:", e);
            }
          }
        }
      }

      // Finalize the chat
      await loadChat(currentChatId);
      setStreamingMessage('');
      setStreamingSteps([]);
    } catch (e) {
      console.error(e);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="flex h-screen w-screen bg-background overflow-hidden font-sans">
      <Sidebar
        chats={chats}
        currentChatId={currentChatId}
        onSelectChat={setCurrentChatId}
        onCreateChat={handleCreateChat}
        onDeleteChat={handleDeleteChat}
        onRenameChat={handleRenameChat}
        onOpenSettings={() => setIsSettingsOpen(true)}
      />
      <main className="flex-1 relative overflow-hidden">
        <ChatInterface
          chatId={currentChatId}
          messages={currentChat?.messages || []}
          onSendMessage={handleSendMessage}
          isLoading={isLoading}
          streamingMessage={streamingMessage}
          streamingSteps={streamingSteps}
        />
      </main>

      <SettingsModal
        isOpen={isSettingsOpen}
        onClose={() => setIsSettingsOpen(false)}
        settings={settings}
        onSave={handleSaveSettings}
      />
    </div>
  );
}

export default App;
