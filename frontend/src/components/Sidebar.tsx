import React, { useState } from 'react';
import * as Lucide from 'lucide-react';
import type { Chat } from '../services/api';
import { motion, AnimatePresence } from 'framer-motion';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';

function cn(...inputs: ClassValue[]) {
    return twMerge(clsx(inputs));
}

interface SidebarProps {
    chats: Chat[];
    currentChatId: number | null;
    onSelectChat: (id: number) => void;
    onCreateChat: () => void;
    onDeleteChat: (id: number) => void;
    onRenameChat: (id: number, title: string) => void;
    onOpenSettings: () => void;
}

export const Sidebar: React.FC<SidebarProps> = ({
    chats,
    currentChatId,
    onSelectChat,
    onCreateChat,
    onDeleteChat,
    onRenameChat,
    onOpenSettings,
}) => {
    const [editingId, setEditingId] = useState<number | null>(null);
    const [editValue, setEditValue] = useState('');

    const startEdit = (chat: Chat) => {
        setEditingId(chat.id);
        setEditValue(chat.title);
    };

    const saveEdit = () => {
        if (editingId && editValue.trim()) {
            onRenameChat(editingId, editValue);
            setEditingId(null);
        }
    };

    return (
        <div className="w-80 h-full flex flex-col bg-zinc-950 border-r border-white/5 overflow-hidden">
            {/* Logo Section */}
            <div className="p-6">
                <div className="flex items-center space-x-3 mb-8">
                    <div className="w-10 h-10 bg-gradient-to-br from-indigo-500 to-violet-600 rounded-xl flex items-center justify-center text-white shadow-lg shadow-indigo-500/20">
                        <Lucide.Cpu size={22} className="text-white" />
                    </div>
                    <div>
                        <h1 className="font-black text-xl tracking-tighter text-white">Advanced RAG</h1>
                    </div>
                </div>

                <button
                    onClick={onCreateChat}
                    className="w-full flex items-center justify-center space-x-2 bg-indigo-600 hover:bg-indigo-500 text-white py-2.5 px-4 rounded-xl shadow-lg transition-all font-medium active:scale-[0.98] group"
                >
                    <Lucide.Plus size={18} className="transition-transform group-hover:rotate-90" />
                    <span>New Session</span>
                </button>
            </div>

            {/* Chat History */}
            <div className="flex-1 overflow-y-auto px-3 pb-6 scrollbar-thin">
                <div className="flex items-center px-3 mb-4 space-x-2">
                    <Lucide.Activity size={10} className="text-zinc-500" />
                    <h3 className="text-[10px] font-bold uppercase tracking-[0.2em] text-zinc-500">History</h3>
                </div>

                <div className="space-y-1">
                    <AnimatePresence mode="popLayout">
                        {chats.map((chat) => (
                            <motion.div
                                key={chat.id}
                                initial={{ opacity: 0, x: -10 }}
                                animate={{ opacity: 1, x: 0 }}
                                exit={{ opacity: 0, scale: 0.95 }}
                                className={cn(
                                    "group relative flex items-center rounded-xl transition-all cursor-pointer",
                                    currentChatId === chat.id
                                        ? "bg-zinc-800 border border-white/10 shadow-sm"
                                        : "hover:bg-zinc-900 border border-transparent"
                                )}
                                onClick={() => onSelectChat(chat.id)}
                            >
                                {editingId === chat.id ? (
                                    <div className="flex-1 flex items-center p-3 space-x-2" onClick={e => e.stopPropagation()}>
                                        <input
                                            autoFocus
                                            className="flex-1 bg-zinc-950 border border-white/10 rounded-lg px-2 py-1 text-sm text-zinc-200 outline-none focus:ring-1 focus:ring-indigo-500"
                                            value={editValue}
                                            onChange={(e) => setEditValue(e.target.value)}
                                            onKeyDown={(e) => e.key === 'Enter' && saveEdit()}
                                        />
                                        <button onClick={saveEdit} className="text-green-500 hover:scale-110 transition-transform"><Lucide.Check size={16} /></button>
                                        <button onClick={() => setEditingId(null)} className="text-zinc-500 hover:text-zinc-300"><Lucide.X size={16} /></button>
                                    </div>
                                ) : (
                                    <>
                                        <div className="flex-1 flex items-center p-3 space-x-3 truncate">
                                            <Lucide.MessageSquare size={15} className={cn("shrink-0", currentChatId === chat.id ? "text-indigo-400" : "text-zinc-500")} />
                                            <span className={cn(
                                                "text-sm font-medium truncate",
                                                currentChatId === chat.id ? "text-zinc-100" : "text-zinc-400 group-hover:text-zinc-200"
                                            )}>
                                                {chat.title}
                                            </span>
                                        </div>
                                        <div className="opacity-0 group-hover:opacity-100 flex items-center pr-2 space-x-1 transition-opacity">
                                            <button
                                                onClick={(e) => { e.stopPropagation(); startEdit(chat); }}
                                                className="p-1.5 hover:bg-white/10 text-zinc-500 hover:text-zinc-300 rounded-lg transition-colors"
                                            >
                                                <Lucide.Edit2 size={12} />
                                            </button>
                                            <button
                                                onClick={(e) => { e.stopPropagation(); onDeleteChat(chat.id); }}
                                                className="p-1.5 hover:bg-red-500/10 text-zinc-500 hover:text-red-500 rounded-lg transition-colors"
                                            >
                                                <Lucide.Trash2 size={12} />
                                            </button>
                                        </div>
                                    </>
                                )}
                            </motion.div>
                        ))}
                    </AnimatePresence>
                </div>
            </div>

            {/* Footer / User Profile Placeholder */}
            <div className="p-4 border-t border-white/5 bg-zinc-950/50">
                <div
                    onClick={onOpenSettings}
                    className="flex items-center space-x-3 px-2 py-2 rounded-xl hover:bg-white/5 transition-colors cursor-pointer group"
                >
                    <div className="w-8 h-8 rounded-full bg-zinc-900 border border-white/5 flex items-center justify-center text-zinc-500 group-hover:border-indigo-500/30 transition-colors">
                        <Lucide.User size={14} />
                    </div>
                    <div className="flex-1 truncate">
                        <p className="text-xs font-bold text-zinc-400 group-hover:text-zinc-200 transition-colors">Local System</p>
                    </div>
                    <Lucide.Settings size={14} className="text-zinc-600 group-hover:text-zinc-400 transition-colors" />
                </div>
            </div>
        </div>
    );
};
