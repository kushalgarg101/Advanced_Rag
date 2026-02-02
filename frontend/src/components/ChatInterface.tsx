import React, { useState, useEffect, useRef } from 'react';
import * as Lucide from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import { motion, AnimatePresence } from 'framer-motion';
import type { Message } from '../services/api';
import { KnowledgePanel } from './KnowledgePanel';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';

function cn(...inputs: ClassValue[]) {
    return twMerge(clsx(inputs));
}

interface ChatInterfaceProps {
    chatId: number | null;
    messages: Message[];
    onSendMessage: (query: string, strategy: string) => void;
    isLoading: boolean;
    streamingMessage: string;
    streamingSteps: string[];
}

interface VerificationPopoverProps {
    report: any;
}

const VerificationPopover: React.FC<VerificationPopoverProps> = ({ report }) => {
    const [isOpen, setIsOpen] = useState(false);

    if (!report || !report.claims) return null;

    const overallScore = report.overall_score || 0;
    const isVerified = overallScore > 0.7;

    return (
        <div className="relative">
            <button
                onClick={() => setIsOpen(!isOpen)}
                className={cn(
                    "flex items-center space-x-1.5 px-2 py-1 rounded-md text-[10px] font-bold uppercase tracking-tighter transition-all active:scale-95 border",
                    isVerified
                        ? "bg-green-500/10 border-green-500/20 text-green-400 hover:bg-green-500/20"
                        : "bg-amber-500/10 border-amber-500/20 text-amber-400 hover:bg-amber-500/20"
                )}
            >
                <Lucide.ShieldCheck size={10} />
                <span>Verified {Math.round(overallScore * 100)}%</span>
            </button>

            <AnimatePresence>
                {isOpen && (
                    <>
                        <div className="fixed inset-0 z-[100]" onClick={() => setIsOpen(false)} />
                        <motion.div
                            initial={{ opacity: 0, scale: 0.9, y: 10 }}
                            animate={{ opacity: 1, scale: 1, y: 0 }}
                            exit={{ opacity: 0, scale: 0.9, y: 10 }}
                            className="absolute bottom-full left-0 mb-3 w-[320px] bg-zinc-900 border border-white/10 rounded-2xl shadow-2xl p-4 z-[110] overflow-hidden"
                        >
                            <div className="flex items-center justify-between mb-4">
                                <div className="flex items-center space-x-2">
                                    <div className="w-6 h-6 bg-indigo-500/10 rounded-lg flex items-center justify-center text-indigo-400">
                                        <Lucide.ShieldCheck size={14} />
                                    </div>
                                    <span className="text-[10px] font-black uppercase tracking-widest text-white">Trust Report</span>
                                </div>
                                <span className="text-xs font-black text-indigo-400">{Math.round(overallScore * 100)}% Confidence</span>
                            </div>

                            <div className="space-y-4 max-h-[300px] overflow-y-auto pr-1 custom-scrollbar">
                                {report.claims.map((claim: any, cIdx: number) => (
                                    <div key={cIdx} className="p-3 rounded-xl bg-black/40 border border-white/5 space-y-2">
                                        <div className="flex items-start justify-between gap-3">
                                            <p className="text-[11px] text-zinc-300 leading-relaxed font-medium">
                                                "{claim.claim}"
                                            </p>
                                            <div className={cn(
                                                "shrink-0 w-8 h-8 rounded-lg flex items-center justify-center text-[10px] font-bold border",
                                                claim.model_score > 0.7 ? "bg-emerald-500/10 border-emerald-500/20 text-emerald-400" : "bg-amber-500/10 border-amber-500/20 text-amber-400"
                                            )}>
                                                {Math.round(claim.model_score * 100)}
                                            </div>
                                        </div>
                                        {claim.model_explain && (
                                            <div className="pt-2 border-t border-white/5">
                                                <div className="text-[8px] font-black uppercase tracking-widest text-zinc-600 mb-1">AI Analyst Notes</div>
                                                <p className="text-[10px] text-zinc-500 italic leading-snug">
                                                    {claim.model_explain}
                                                </p>
                                            </div>
                                        )}
                                    </div>
                                ))}
                            </div>

                            <div className="mt-4 pt-3 border-t border-white/5 flex items-center justify-between">
                                <span className="text-[8px] text-zinc-600 font-bold uppercase tracking-widest">Fact-checked via RAG Logic</span>
                                <Lucide.Info size={10} className="text-zinc-600" />
                            </div>
                        </motion.div>
                    </>
                )}
            </AnimatePresence>
        </div>
    );
};

interface CitationProps {
    index: number;
    source: any;
}

const Citation: React.FC<CitationProps> = ({ index, source }) => {
    const [isHovered, setIsHovered] = useState(false);

    return (
        <span className="relative inline-block align-super -top-0.5 mx-[1px]">
            <button
                type="button"
                onMouseEnter={() => setIsHovered(true)}
                onMouseLeave={() => setIsHovered(false)}
                onClick={(e) => {
                    e.preventDefault();
                    e.stopPropagation();
                }}
                className="inline-flex items-center justify-center min-w-[18px] h-[18px] px-1 text-[10px] font-bold text-white bg-indigo-600 hover:bg-indigo-500 rounded-md cursor-help transition-all shadow-md shadow-indigo-500/30 select-none ring-1 ring-indigo-400/50"
            >
                {index}
            </button>

            <AnimatePresence>
                {isHovered && (
                    <motion.div
                        initial={{ opacity: 0, y: 8, scale: 0.9 }}
                        animate={{ opacity: 1, y: 0, scale: 1 }}
                        exit={{ opacity: 0, y: 8, scale: 0.9 }}
                        transition={{ duration: 0.15 }}
                        className="absolute bottom-full left-1/2 -translate-x-1/2 mb-3 w-72 p-4 bg-zinc-900/95 backdrop-blur-sm border border-indigo-500/30 rounded-xl shadow-2xl shadow-black/50 z-[200] pointer-events-none"
                    >
                        {/* Header */}
                        <div className="flex items-center space-x-2 mb-3 pb-2 border-b border-white/10">
                            <div className="w-6 h-6 bg-indigo-500/20 rounded-lg flex items-center justify-center">
                                <Lucide.FileText size={12} className="text-indigo-400" />
                            </div>
                            <span className="text-[11px] font-bold text-white truncate flex-1">
                                {source?.metadata?.source?.split('/').pop() || source?.metadata?.filename || "Document"}
                            </span>
                            <span className="text-[9px] font-bold text-indigo-400 bg-indigo-500/20 px-1.5 py-0.5 rounded">
                                [{index}]
                            </span>
                        </div>

                        {/* Content Preview */}
                        <p className="text-[11px] text-zinc-300 leading-relaxed line-clamp-5">
                            {source?.text || source?.page_content || "No preview available for this source."}
                        </p>

                        {/* Footer */}
                        <div className="mt-3 pt-2 border-t border-white/5 flex items-center justify-between">
                            <span className="text-[9px] text-zinc-500 font-medium">
                                Relevance: <span className="text-indigo-400 font-bold">{Math.round((source?.score || 0) * 100)}%</span>
                            </span>
                            <span className="text-[8px] text-zinc-600 uppercase tracking-widest">Hover to view</span>
                        </div>
                    </motion.div>
                )}
            </AnimatePresence>
        </span>
    );
};

const transformCitations = (content: string) => {
    // Matches [N] where N is 1-2 digits, NOT preceded by an equals sign or identifier chars
    // This converts citations like [1] or [12] to markdown links that our custom component handles
    return content.replace(/(?<![a-zA-Z_=])\[(\d{1,2})\](?!\()/g, '[$1](citation:$1)');
};

export const ChatInterface: React.FC<ChatInterfaceProps> = ({
    chatId,
    messages,
    onSendMessage,
    isLoading,
    streamingMessage,
    streamingSteps
}) => {
    const [input, setInput] = useState('');
    const messagesEndRef = useRef<HTMLDivElement>(null);
    const [selectedSource, setSelectedSource] = useState<any>(null);
    const [strategy, setStrategy] = useState('auto');
    const [showKnowledgePanel, setShowKnowledgePanel] = useState(false);

    const scrollToBottom = () => {
        messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    };

    useEffect(scrollToBottom, [messages, streamingMessage]);

    const handleSubmit = (e: React.FormEvent) => {
        e.preventDefault();
        if (input.trim() && !isLoading) {
            onSendMessage(input, strategy);
            setInput('');
        }
    };

    // Helper to render the pipeline step icons
    const renderStepIcon = (step: string) => {
        const lower = step.toLowerCase();
        if (lower.includes('routing') || lower.includes('strategy')) return <Lucide.Shuffle size={12} />;
        if (lower.includes('intelligence') || lower.includes('expansion')) return <Lucide.Zap size={12} />;
        if (lower.includes('retrieval') || lower.includes('knowledge')) return <Lucide.Search size={12} />;
        if (lower.includes('refinement') || lower.includes('reranking')) return <Lucide.Layers size={12} />;
        if (lower.includes('synthesis')) return <Lucide.Bot size={12} />;
        if (lower.includes('fusion') || lower.includes('validation') || lower.includes('verified') || lower.includes('fact-checked')) return <Lucide.CheckCircle2 size={12} />;
        return <Lucide.Activity size={12} />;
    };

    return (
        <div className="flex flex-col h-full bg-zinc-950 relative overflow-hidden">
            {/* KnowledgePanel removed from top */}

            {/* Immersive Header Backdrop */}
            <div className="absolute top-0 left-0 w-full h-[300px] bg-gradient-to-b from-indigo-600/10 via-transparent to-transparent pointer-events-none z-0" />

            {/* Messages Area */}
            <div className="flex-1 overflow-y-auto pt-8 pb-4 px-4 sm:px-6 relative z-10 scrollbar-thin scrollbar-thumb-white/5">
                <div className="max-w-4xl mx-auto space-y-12">
                    {messages.length === 0 && !streamingMessage && (
                        <div className="h-[60vh] flex flex-col items-center justify-center text-center space-y-6 animate-in">
                            <div className="p-4 bg-indigo-500/10 rounded-2xl border border-indigo-500/20 shadow-2xl shadow-indigo-500/10 mb-2">
                                <Lucide.Bot size={48} className="text-indigo-400" />
                            </div>
                            <div>
                                <h2 className="text-3xl font-bold text-white tracking-tight mb-3">Lego RAG Assistant</h2>
                                <p className="text-zinc-400 max-w-sm font-medium leading-relaxed">
                                    Knowledge Graph + Hierarchical RAG. <br />
                                    Modular pipeline tracking enabled.
                                </p>
                            </div>
                            <div className="grid grid-cols-2 gap-3 w-full max-w-md pt-4">
                                <div className="bento-card p-4 text-left group cursor-pointer hover:bg-zinc-800/80 transition-all border-white/5" onClick={() => setInput("Explain the Modular RAG architecture.")}>
                                    <div className="text-indigo-400 mb-2"><Lucide.Layers size={18} /></div>
                                    <div className="text-xs font-bold text-zinc-200 mb-1">Architecture</div>
                                    <div className="text-[10px] text-zinc-500 line-clamp-2">Explain the Modular RAG architecture.</div>
                                </div>
                                <div className="bento-card p-4 text-left group cursor-pointer hover:bg-zinc-800/80 transition-all border-white/5" onClick={() => setInput("How does HyDE work?")}>
                                    <div className="text-indigo-400 mb-2"><Lucide.Zap size={18} /></div>
                                    <div className="text-xs font-bold text-zinc-200 mb-1">Retrieve</div>
                                    <div className="text-[10px] text-zinc-500 line-clamp-2">How does HyDE work?</div>
                                </div>
                            </div>
                        </div>
                    )}

                    {messages.map((msg, idx) => (
                        <motion.div
                            key={idx}
                            initial={{ opacity: 0, y: 10 }}
                            animate={{ opacity: 1, y: 0 }}
                            className={cn(
                                "flex flex-col space-y-4",
                                msg.role === 'user' ? "items-end" : "items-start"
                            )}
                        >
                            {/* Role Indicator */}
                            <div className={cn(
                                "flex items-center space-x-2 text-[10px] font-bold uppercase tracking-widest text-zinc-500 mb-1 px-4",
                                msg.role === 'user' ? "flex-row-reverse space-x-reverse" : "flex-row"
                            )}>
                                {msg.role === 'user' ? <Lucide.User size={12} /> : <Lucide.Bot size={12} className="text-indigo-400" />}
                                <span>{msg.role === 'user' ? "Local User" : "RAG Assistant"}</span>
                            </div>

                            {/* Message Bubble */}
                            <div className={cn(
                                "max-w-[90%] sm:max-w-[85%] rounded-[1.5rem] p-5.5",
                                msg.role === 'user'
                                    ? "bg-indigo-600 text-white shadow-xl shadow-indigo-600/10 rounded-tr-[0.2rem] font-medium"
                                    : "bg-zinc-900 border border-white/10 text-zinc-200 shadow-md rounded-tl-[0.2rem]"
                            )}>
                                <div className="prose prose-zinc prose-sm max-w-none prose-invert font-normal">
                                    <ReactMarkdown
                                        components={{
                                            a: ({ href, children }: any) => {
                                                if (href?.startsWith('citation:')) {
                                                    const index = parseInt(href.replace('citation:', ''), 10);
                                                    const source = msg.sources ? msg.sources[index - 1] : null;
                                                    return <Citation index={index} source={source} />;
                                                }
                                                return <a href={href} target="_blank" rel="noopener noreferrer" className="text-indigo-400 hover:underline">{children}</a>;
                                            }
                                        }}
                                    >
                                        {transformCitations(msg.content)}
                                    </ReactMarkdown>
                                </div>

                                {/* Process Steps (Pipeline Tracking) */}
                                {msg.process_steps && msg.process_steps.length > 0 && (
                                    <div className="mt-8 p-3 rounded-xl bg-black/30 border border-white/5">
                                        <div className="flex items-center space-x-2 text-[9px] font-bold uppercase tracking-widest text-zinc-500 mb-3 ml-1">
                                            <Lucide.Activity size={10} />
                                            <span>Pipeline Trace</span>
                                        </div>
                                        <div className="flex flex-wrap items-center gap-2">
                                            {msg.process_steps.map((step, sIdx) => (
                                                <div key={sIdx} className="flex items-center space-x-1.5 px-2 py-1 rounded-md bg-zinc-800 border border-white/5 text-zinc-300 text-[10px] font-medium transition-colors hover:bg-zinc-700">
                                                    <span className="text-indigo-400">{renderStepIcon(step.step)}</span>
                                                    <span>{step.step.replace(/\[.*\]\s*/, '')}</span>
                                                </div>
                                            ))}
                                            <VerificationPopover report={msg.verification_report} />
                                        </div>
                                    </div>
                                )}

                                {/* Citations */}
                                {msg.sources && msg.sources.length > 0 && (
                                    <div className="mt-6 flex items-center gap-3">
                                        <div className="text-[9px] font-bold uppercase tracking-widest text-zinc-600">Context:</div>
                                        <div className="flex flex-wrap gap-1.5">
                                            {msg.sources.map((src, sIdx) => (
                                                <button
                                                    key={sIdx}
                                                    onClick={() => setSelectedSource(src)}
                                                    className="group flex items-center space-x-1.5 px-2.5 py-1.5 rounded-lg bg-indigo-500/5 hover:bg-indigo-500/10 border border-indigo-500/10 hover:border-indigo-500/20 text-indigo-400 transition-all active:scale-95"
                                                >
                                                    <Lucide.FileText size={12} className="group-hover:scale-110 transition-transform" />
                                                    <span className="text-[10px] font-bold uppercase tracking-tighter">[{sIdx + 1}]</span>
                                                </button>
                                            ))}
                                        </div>
                                    </div>
                                )}
                            </div>
                        </motion.div>
                    ))}

                    {/* Streaming / Loading States */}
                    {(streamingMessage || (isLoading && !streamingMessage)) && (
                        <div className="flex flex-col space-y-4 items-start">
                            <div className="flex items-center space-x-2 text-[10px] font-bold uppercase tracking-widest text-zinc-500 mb-1 px-4">
                                <Lucide.Bot size={12} className="text-indigo-400" />
                                <span>RAG Assistant</span>
                            </div>

                            <div className="max-w-[90%] sm:max-w-[85%] rounded-[1.5rem] p-5.5 bg-zinc-900 border border-indigo-500/20 text-zinc-200 shadow-2xl shadow-indigo-500/5 rounded-tl-[0.2rem]">
                                {isLoading && !streamingMessage && (
                                    <div className="flex items-center space-x-3 py-4 text-zinc-400">
                                        <Lucide.Loader2 className="animate-spin text-indigo-500" size={20} />
                                        <span className="text-sm font-medium animate-pulse">Initializing pipeline...</span>
                                    </div>
                                )}

                                {streamingMessage && (
                                    <div className="prose prose-zinc prose-sm max-w-none prose-invert pb-4 border-b border-white/5 mb-6">
                                        <ReactMarkdown
                                            components={{
                                                a: ({ href, children }: any) => {
                                                    if (href?.startsWith('citation:')) {
                                                        const index = parseInt(href.replace('citation:', ''), 10);
                                                        // Note: sources might not be available yet in matching message if streaming
                                                        // but often we have them separately or they appear at the end.
                                                        return <Citation index={index} source={null} />;
                                                    }
                                                    return <a href={href} target="_blank" rel="noopener noreferrer" className="text-indigo-400 hover:underline">{children}</a>;
                                                }
                                            }}
                                        >
                                            {transformCitations(streamingMessage)}
                                        </ReactMarkdown>
                                        <span className="inline-block w-1.5 h-4 bg-indigo-500 ml-1 animate-pulse align-middle" />
                                    </div>
                                )}

                                <div className="space-y-2">
                                    <div className="flex items-center space-x-2 text-[9px] font-bold uppercase tracking-widest text-zinc-500 mb-1 ml-1">
                                        <Lucide.Activity size={10} className="animate-pulse" />
                                        <span>Stream Data</span>
                                    </div>
                                    <div className="flex flex-wrap gap-2">
                                        {streamingSteps.map((step, sIdx) => (
                                            <motion.div
                                                key={sIdx}
                                                initial={{ scale: 0.9, opacity: 0 }}
                                                animate={{ scale: 1, opacity: 1 }}
                                                className="flex items-center space-x-1.5 px-2 py-1 rounded-md bg-indigo-500/10 border border-indigo-500/20 text-indigo-400 text-[10px] font-medium"
                                            >
                                                <span className="animate-bounce">{renderStepIcon(step)}</span>
                                                <span>{step.replace(/\[.*\]\s*/, '')}</span>
                                            </motion.div>
                                        ))}
                                    </div>
                                </div>
                            </div>
                        </div>
                    )}
                    <div ref={messagesEndRef} className="h-8" />
                </div>
            </div>

            {/* Input Overlay with Blurred Border */}
            <div className="p-6 pt-2 relative z-30">
                {/* Simplified Strategy Descriptions with Use Cases */}
                <AnimatePresence mode="wait">
                    <motion.div
                        key={strategy}
                        initial={{ opacity: 0, y: 5 }}
                        animate={{ opacity: 1, y: 0 }}
                        exit={{ opacity: 0, y: -5 }}
                        className="max-w-4xl mx-auto mb-3 px-3 py-2 bg-indigo-500/5 border border-indigo-500/10 rounded-xl flex flex-col space-y-1"
                    >
                        <div className="flex items-center space-x-2 text-[10px] font-bold text-indigo-400 uppercase tracking-widest">
                            <Lucide.Info size={10} />
                            <span>Recommended Use Case</span>
                        </div>
                        <span className="text-[11px] text-zinc-300 leading-relaxed">
                            {strategy === 'auto' && "The smart default. Select this if you're not sure—the AI will figure out the best way to answer your question."}
                            {strategy === 'parallel' && "Best for: High-stakes questions where you need the most accurate, multi-verified answer possible."}
                            {strategy === 'research' && "Best for: Complex topics that require a multi-paragraph, report-style synthesis of many different facts."}
                            {strategy === 'graph' && "Best for: Deep-diving into how specific people, projects, or concepts are related to each other."}
                            {strategy === 'fast' && "Best for: Simple factual lookups (like 'What is X?') where speed is more important than deep analysis."}
                            {strategy === 'web' && "Best for: Questions about recent news or external information not found in your uploaded documents."}
                        </span>
                    </motion.div>
                </AnimatePresence>

                <div className="max-w-4xl mx-auto mb-4 flex items-center gap-3 overflow-x-auto pb-1 scrollbar-none px-1">
                    {/* Category: Smart */}
                    <div className="flex items-center gap-2">
                        <button
                            onClick={() => setStrategy('auto')}
                            className={cn(
                                "flex items-center space-x-2 px-4 py-2.5 rounded-xl border transition-all whitespace-nowrap group relative",
                                strategy === 'auto'
                                    ? "bg-indigo-500/20 border-indigo-500/40 text-indigo-400 shadow-[0_0_25px_rgba(79,70,229,0.3)] ring-1 ring-indigo-500/40"
                                    : "bg-zinc-900/40 border-white/5 text-zinc-500 hover:border-white/10 hover:bg-zinc-900/60"
                            )}
                        >
                            {strategy === 'auto' && (
                                <motion.div layoutId="active-pill" className="absolute inset-0 bg-indigo-500/5 rounded-xl -z-10" />
                            )}
                            <Lucide.Shuffle size={12} className={cn("transition-all duration-300", strategy === 'auto' ? "text-indigo-400 scale-110" : "text-zinc-600")} />
                            <div className="flex flex-col items-start leading-none space-y-0.5">
                                <span className="text-[10px] font-black uppercase tracking-tight">Smart Auto</span>
                                <span className="text-[8px] opacity-40 font-bold uppercase tracking-widest text-indigo-400/80">Default</span>
                            </div>
                        </button>
                    </div>

                    <div className="h-6 w-px bg-white/5 mx-1 shadow-sm" />

                    {/* Category: Advanced */}
                    <div className="flex items-center gap-2">
                        {[
                            { id: 'parallel', label: 'Max Accuracy', icon: <Lucide.GitBranch size={12} />, desc: 'Verified' },
                            { id: 'research', label: 'Deep Dive', icon: <Lucide.Search size={12} />, desc: 'Expert' },
                            { id: 'graph', label: 'Connect Dots', icon: <Lucide.Share2 size={12} />, desc: 'Entities' },
                        ].map((s) => (
                            <button
                                key={s.id}
                                onClick={() => setStrategy(s.id)}
                                className={cn(
                                    "flex items-center space-x-2 px-4 py-2.5 rounded-xl border transition-all whitespace-nowrap group relative",
                                    strategy === s.id
                                        ? "bg-indigo-500/20 border-indigo-500/40 text-indigo-400 shadow-[0_0_20px_rgba(79,70,229,0.15)] ring-1 ring-indigo-500/20"
                                        : "bg-zinc-900/40 border-white/5 text-zinc-500 hover:border-white/10 hover:bg-zinc-900/60"
                                )}
                            >
                                {strategy === s.id && (
                                    <motion.div layoutId="active-pill" className="absolute inset-0 bg-indigo-500/5 rounded-xl -z-10" />
                                )}
                                <span className={cn(
                                    "transition-all duration-300 group-hover:scale-125",
                                    strategy === s.id ? "text-indigo-400" : "text-zinc-600"
                                )}>{s.icon}</span>
                                <div className="flex flex-col items-start leading-none space-y-0.5">
                                    <span className="text-[10px] font-black uppercase tracking-tight">{s.label}</span>
                                    <span className="text-[8px] opacity-40 font-bold uppercase tracking-widest">{s.desc}</span>
                                </div>
                            </button>
                        ))}
                    </div>

                    <div className="h-6 w-px bg-white/5 mx-1" />

                    {/* Category: Speed/Utility */}
                    <div className="flex items-center gap-2">
                        {[
                            { id: 'fast', label: 'Instant Fact', icon: <Lucide.Zap size={12} />, desc: 'Speed' },
                            { id: 'web', label: 'Web Intel', icon: <Lucide.Globe size={12} />, desc: 'Live' },
                        ].map((s) => (
                            <button
                                key={s.id}
                                onClick={() => setStrategy(s.id)}
                                className={cn(
                                    "flex items-center space-x-2 px-4 py-2.5 rounded-xl border transition-all whitespace-nowrap group relative",
                                    strategy === s.id
                                        ? "bg-indigo-500/20 border-indigo-500/40 text-indigo-400 shadow-[0_0_20px_rgba(79,70,229,0.15)] ring-1 ring-indigo-500/20"
                                        : "bg-zinc-900/40 border-white/5 text-zinc-500 hover:border-white/10 hover:bg-zinc-900/60"
                                )}
                            >
                                {strategy === s.id && (
                                    <motion.div layoutId="active-pill" className="absolute inset-0 bg-indigo-500/5 rounded-xl -z-10" />
                                )}
                                <span className={cn(
                                    "transition-all duration-300 group-hover:scale-125",
                                    strategy === s.id ? "text-indigo-400" : "text-zinc-600"
                                )}>{s.icon}</span>
                                <div className="flex flex-col items-start leading-none space-y-0.5">
                                    <span className="text-[10px] font-black uppercase tracking-tight">{s.label}</span>
                                    <span className="text-[8px] opacity-40 font-bold uppercase tracking-widest">{s.desc}</span>
                                </div>
                            </button>
                        ))}
                    </div>
                </div>
                <div className="max-w-4xl mx-auto relative group">
                    <div className="absolute -inset-0.5 bg-gradient-to-r from-indigo-500/50 to-violet-500/50 rounded-2xl blur opacity-20 group-hover:opacity-40 transition-opacity" />

                    {/* Knowledge Panel Popover */}
                    <AnimatePresence>
                        {showKnowledgePanel && (
                            <motion.div
                                initial={{ opacity: 0, y: 10, scale: 0.95 }}
                                animate={{ opacity: 1, y: 0, scale: 1 }}
                                exit={{ opacity: 0, y: 10, scale: 0.95 }}
                                className="absolute bottom-full left-0 w-full mb-3 z-40"
                            >
                                <div className="bg-zinc-900/90 backdrop-blur-xl border border-white/10 rounded-2xl shadow-2xl overflow-hidden ring-1 ring-white/5">
                                    <KnowledgePanel chatId={chatId} className="max-h-[300px]" />
                                </div>
                            </motion.div>
                        )}
                    </AnimatePresence>

                    <form onSubmit={handleSubmit} className="relative flex items-center bg-zinc-900 border border-white/10 rounded-2xl overflow-hidden focus-within:border-indigo-500/50 transition-all p-1 shadow-2xl shadow-black/50">
                        <button
                            type="button"
                            onClick={() => setShowKnowledgePanel(!showKnowledgePanel)}
                            className={cn(
                                "p-3 rounded-xl ml-1 transition-colors",
                                showKnowledgePanel ? "bg-indigo-500/20 text-indigo-400" : "text-zinc-500 hover:text-zinc-300 hover:bg-white/5"
                            )}
                        >
                            <Lucide.Database size={18} />
                        </button>
                        <input
                            type="text"
                            value={input}
                            onChange={(e) => setInput(e.target.value)}
                            placeholder={chatId ? "Query the knowledge base... [Enter]" : "Start a session to continue"}
                            disabled={!chatId || isLoading}
                            className="flex-1 bg-transparent border-none py-4 px-4 text-zinc-100 placeholder:text-zinc-600 outline-none text-sm font-medium disabled:opacity-50"
                        />
                        <button
                            type="submit"
                            disabled={!input.trim() || !chatId || isLoading}
                            className="h-11 w-11 bg-indigo-600 hover:bg-indigo-500 text-white rounded-xl flex items-center justify-center transition-all disabled:opacity-50 active:scale-95 shadow-lg shadow-indigo-600/20"
                        >
                            <Lucide.Send size={18} />
                        </button>
                    </form>
                </div>
                <p className="text-[9px] text-zinc-600 text-center mt-3 font-bold uppercase tracking-widest">
                    Advanced RAG - Hierarchical Knowledge Retrieval System
                </p>
            </div>

            {/* Source Detail Overlay (Immersive) */}
            <AnimatePresence>
                {selectedSource && (
                    <motion.div
                        initial={{ opacity: 0 }}
                        animate={{ opacity: 1 }}
                        exit={{ opacity: 0 }}
                        className="fixed inset-0 z-[100] bg-black/80 backdrop-blur-xl flex items-center justify-center p-4 sm:p-10"
                        onClick={() => setSelectedSource(null)}
                    >
                        <motion.div
                            initial={{ scale: 0.95, y: 20, opacity: 0 }}
                            animate={{ scale: 1, y: 0, opacity: 1 }}
                            exit={{ scale: 0.95, y: 20, opacity: 0 }}
                            className="bg-zinc-950 border border-white/10 rounded-3xl w-full max-w-4xl h-full sm:h-[85vh] flex flex-col overflow-hidden shadow-[0_0_100px_rgba(79,70,229,0.1)]"
                            onClick={e => e.stopPropagation()}
                        >
                            <div className="p-8 border-b border-white/5 flex items-center justify-between bg-zinc-900/50">
                                <div className="flex items-center space-x-6">
                                    <div className="w-14 h-14 bg-indigo-500/10 rounded-2xl border border-indigo-500/20 flex items-center justify-center text-indigo-400">
                                        <Lucide.FileText size={24} />
                                    </div>
                                    <div>
                                        <h3 className="font-bold text-xl text-white tracking-tight mb-1">
                                            {selectedSource.metadata?.source || "Context Chunk"}
                                        </h3>
                                        <div className="flex items-center space-x-3 text-[10px] font-bold text-zinc-500 uppercase tracking-widest">
                                            <span className="flex items-center gap-1"><Lucide.Layers size={10} /> Page {selectedSource.metadata?.page ?? 'N/A'}</span>
                                            <span className="w-1 h-1 rounded-full bg-zinc-700" />
                                            <span className={cn(
                                                "flex items-center gap-1 font-black",
                                                (selectedSource.score ?? 0) > 0.85 ? 'text-emerald-400' :
                                                    (selectedSource.score ?? 0) > 0.7 ? 'text-indigo-400' :
                                                        (selectedSource.score ?? 0) > 0.5 ? 'text-amber-400' : 'text-zinc-500'
                                            )}>
                                                <Lucide.Activity size={10} />
                                                {selectedSource.metadata?.retrieval_origin?.toUpperCase() || 'DOCUMENT'} {Math.min(100, (selectedSource.score ?? 0) * 100).toFixed(0)}%
                                            </span>
                                        </div>
                                    </div>
                                </div>
                                <button
                                    onClick={() => setSelectedSource(null)}
                                    className="h-10 w-10 bg-zinc-900 border border-white/5 rounded-full flex items-center justify-center hover:bg-white/5 transition-colors text-zinc-400"
                                >
                                    <Lucide.X size={20} />
                                </button>
                            </div>
                            <div className="flex-1 overflow-y-auto p-10 bg-zinc-950/30">
                                <div className="max-w-3xl mx-auto">
                                    <div className="flex items-center space-x-2 text-[10px] font-bold uppercase tracking-widest text-zinc-600 mb-8 pb-4 border-b border-white/5">
                                        <Lucide.Info size={12} />
                                        <span>Document Context Content</span>
                                    </div>
                                    <div className="text-zinc-300 leading-relaxed font-medium space-y-6">
                                        {selectedSource.text}
                                    </div>

                                    <div className="mt-16 pt-8 border-t border-white/5 grid grid-cols-2 gap-8">
                                        <div className="space-y-4">
                                            <h4 className="text-xs font-bold text-white uppercase tracking-widest">Metadata</h4>
                                            <div className="grid grid-cols-2 gap-2">
                                                {Object.entries(selectedSource.metadata || {}).map(([key, value]: [string, any]) => (
                                                    <div key={key} className="p-2 rounded-lg bg-white/5 border border-white/5">
                                                        <div className="text-[8px] font-bold text-zinc-500 uppercase">{key}</div>
                                                        <div className="text-[10px] text-zinc-300 truncate">{String(value)}</div>
                                                    </div>
                                                ))}
                                            </div>
                                        </div>
                                        <div className="p-6 rounded-2xl bg-indigo-500/5 border border-indigo-500/10 flex flex-col items-center justify-center text-center">
                                            <div className="text-4xl font-black text-indigo-500 mb-1">{Math.min(100, (selectedSource.score ?? 0) * 100).toFixed(1)}%</div>
                                            <div className="text-[10px] font-bold text-zinc-500 uppercase tracking-widest">Relevance Match</div>
                                        </div>
                                    </div>
                                </div>
                            </div>
                        </motion.div>
                    </motion.div>
                )}
            </AnimatePresence>
        </div>
    );
};
