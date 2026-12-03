export function QuickReplies({
  options,
  onPick,
  disabled,
}: {
  options: string[];
  onPick: (option: string) => void;
  disabled?: boolean;
}) {
  if (options.length === 0) return null;
  return (
    <div className="quick-replies" role="group" aria-label="Quick replies">
      {options.map((option) => (
        <button key={option} type="button" disabled={disabled} onClick={() => onPick(option)}>
          {option}
        </button>
      ))}
    </div>
  );
}
